# Real-Time Multimodal Voice Agent

Streams webcam video and microphone audio from the browser to a Python server over a WebSocket. The goal is a spoken reply that starts in under 500 ms after the user stops talking, and that stops in under 150 ms when the user interrupts.

**Status:** all four phases are done:
* Phase 1: streaming ingestion and VAD
* Phase 2: dynamic visual buffering and token optimisation
* Phase 3: pipelined streaming inference (speech-to-text → vision-language model → text-to-speech)
* Phase 4: barge-in with a reference-based echo guard, and profiling

**Headline numbers (measured, see the results sections):**
* **VAD:** F1 0.984, with 0 false turns on noisy test audio.
* **Frames:** 96% dropped, while catching 96.5% of scene changes.
* **Visual context:** 55% fewer image tokens than 1 fps sampling, with higher coverage.
* **Pipeline overhead:** under 10 ms.
* **Barge-in:** playback stops **~100 ms after the user starts speaking**, and **under 2 ms after the interruption is confirmed**. Zero false interruptions from speaker echo.

---

## Architecture

```
Browser                                         Server (FastAPI + asyncio, one Session per connection)
───────                                         ───────────────────────────────────────────────────────
mic ─► AudioWorklet (48k→16k, PCM16, 32 ms) ─┐
                                             ├─► WebSocket /ws ─► receiver ─┬─ audio_q ─► vad_worker (Silero ONNX + segmenter)
webcam ─► canvas ─► JPEG @ 2–5 fps ──────────┘   (binary frames)           └─ frame slot (newest only) ─► video_worker
          ▲ (adaptive: video_rate)                                                     (FrameFilter → KeyframeBuffer)
          │                                                                              │
          │                   EventBus: speech_start · speech_end · vad_prob · keyframe · visual_context · stats
          │                                                                              │
          │                             turn_vision: on speech_end → flush + select ≤3 keyframes ─┤
          └──────────────────────────── video_rate_controller: static scene → 2 fps ─────────────┤
                                                                                                │
  agent (Phase 3): speech_pause ─► STT (Groq Whisper) ─► vision_for_turn() ─► VLM stream (Groq Qwen) ─► chunker ─► TTS (Piper, local)
                   speech_resume ─► cancel          speech_end ─► open the audio gate ──────────────────────────────┐
  barge-in (Phase 4): every mic frame while the agent talks ─► Silero p + loudness vs predicted echo (echo.py)     │
                   ─► on_barge_in(): stop message via priority queue ─► purge queued audio ─► cancel VLM/TTS     │
                                                                                                                     ▼
UI (VAD, keyframes, chat, latency) ◄── JSON + PCM audio frames ◄── sender ◄── out_q ◄── client_forwarder / send_audio()
                                                                logger ─► logs/session-*.jsonl
```

Design points:

* **Decoupled stages.** Each stage is its own asyncio task. Stages talk only through queues and a publish/subscribe `EventBus`. Later phases (STT, VLM, TTS, barge-in) subscribe to `speech_end` and `speech_start` without changing ingestion code.
* **Single writer.** Only the `sender` task writes to the socket, so messages never interleave.
* **Backpressure.**
  * Audio queue is bounded. If it fills, the oldest frame is dropped and counted, so the socket is never blocked.
  * Video keeps only the newest frame.
  * The browser skips video frames when `ws.bufferedAmount` is high. Audio always goes first.
* **Robustness.**
  * Malformed messages are counted and reported, and never crash the session.
  * The client reconnects with exponential backoff (0.5 s → 8 s).
  * A ping/pong runs every 2 s to measure round-trip time.
  * All tasks are cancelled and cleaned up on disconnect.
* **VAD.**
  * Model: Silero VAD v5 run directly with ONNX Runtime on CPU (no PyTorch needed), about 0.15 ms per 32 ms frame.
  * Hysteresis: speech starts at probability ≥ 0.5 and ends below 0.35.
  * Minimum speech of 96 ms, so clicks and knocks don't start a turn.
  * Minimum silence of 320 ms, so pauses between words don't end a turn.
  * 256 ms of pre-roll, so the first syllable isn't cut off.

* **Visual buffering (Phase 2).** See [Phase 2 design](#phase-2-dynamic-visual-buffering) below.

### Wire protocol

Binary messages: `[1 byte type][float64 LE timestamp ms][payload]`

| type | direction | payload |
|---|---|---|
| `0x01` | client → server | PCM16 mono 16 kHz audio (512 samples = 32 ms) |
| `0x02` | client → server | JPEG frame |
| `0x03` | server → client | PCM16 TTS audio (Phase 3) |

Control messages are JSON text: `hello`, `ping`/`pong`, `speech_start`, `speech_end`, `vad_prob`, `stats`, `error`, `keyframe`, `visual_context`, and `video_rate` (server → client: change the capture fps).

---

## Phase 2: dynamic visual buffering

The problem: a webcam at 5 fps produces 300 frames a minute. Sending them all to a vision-language model would blow up the context window, the token cost and the latency. Sending a single snapshot when the user stops talking misses anything shown *while* they were talking ("this one… and now this one").

The design has four layers, from cheapest to most selective:

1. **Adaptive capture rate (at the source).**
   * After 3 s with no visual change, and while the user isn't talking, the server sends `video_rate: 2`. The browser then captures and uploads fewer frames.
   * Any change, or `speech_start`, switches it back to 5 fps.
   * This saves bandwidth, JPEG encoding in the browser, and decoding on the server.

2. **FrameFilter (`server/app/vision.py`).** Checks each frame for new information in about 2.8 ms.
   * Decodes the JPEG directly to 160×120 using libjpeg DCT scaling, which is about 4× cheaper than a full decode.
   * Converts to YCbCr and pools to an 80×60 signature.
   * Compares to the last keyframe on an 8×6 grid and takes the **maximum** cell change. A small new object or a changed label still counts, while sensor noise averages out inside each cell.
   * Removes global brightness first, so auto-exposure flicker is ignored. A real lights-on/off change is caught by a separate brightness threshold.
   * Compares colour channels too, so a red→green swap with the same brightness counts.
   * **Shift-tolerant:** each pixel is compared within ±1 signature pixel (about 8 px at 640×480), so a person swaying or the camera jittering doesn't count.
   * **Adaptive noise floor:** thresholds never go below 3× the camera's median frame-to-frame noise.
   * **Settle before keeping:** after a change, it waits for 2 calm frames and keeps that frame. This gives "the object being held up" rather than a blurred hand.
     * If the scene never settles, it keeps the **sharpest** frame (by variance of the Laplacian) within 800 ms.
     * Later, if the scene settles and differs from that frame, or is visibly sharper, it replaces it with a clean one.

3. **KeyframeBuffer.** Holds the last 8 keyframes.
   * Each is resized to 512 px and JPEG/base64-encoded **when it is kept**, so no image work sits on the critical path when the user stops talking.

4. **Per-turn selection.** On `speech_end`, the server:
   * **Flushes** any change still in progress, so the model sees the current scene.
   * Always includes the newest keyframe, which shows what the camera sees now.
   * Greedily adds up to 2 more of the most *different* keyframes from the user's turn, including what was on screen when they started talking.
   * Skips near-duplicates.

   This bounds image tokens per turn, and spends them only on images that differ.

The browser shows the kept keyframes, and for every turn, exactly which images would be sent and how many tokens that saves.

---

## Phase 3: pipelined streaming inference

| Stage | Model | Runs on | Why |
|---|---|---|---|
| Speech-to-text | `whisper-large-v3-turbo` | Groq (free tier) | Very fast; WAV and `language=en` lower latency further |
| Vision + reasoning | `qwen/qwen3.8-27b` | Groq (free tier) | Groq's vision model; up to 3 images/request; streaming; thinking turned off with `reasoning_effort: none` |
| Text-to-speech | Piper `en_US-lessac-medium` | Your CPU | Free, no network, about 50–150 ms per short phrase |

Without a `GROQ_API_KEY` the server runs in **mock mode**. Speech-to-text and the vision model are simulated (180 ms and 250 ms), so the whole pipeline, the UI and the benchmark can be tested offline.

**How it stays fast:**

1. **Speculative start.** The VAD emits `speech_pause` after just 128 ms of silence, and the whole reply pipeline starts then.
   * The reply's audio waits behind a gate until `speech_end` (320 ms) confirms the turn is over.
   * If the user keeps talking (`speech_resume`), the speculative reply is cancelled.
   * Effect: about 190 ms of the end-of-turn silence wait is overlapped with model work.
2. **Streaming at every step.**
   * VLM tokens stream in, and a `Chunker` cuts the **first** speakable piece as early as possible: at the first comma or full stop after 3 or more words, or after 8 words at most.
   * Later pieces follow sentence boundaries, so speech sounds natural.
   * Each piece is synthesised while the VLM keeps generating, and sent as 100 ms PCM frames that the browser schedules gaplessly.
3. **Nothing slow on the critical path.**
   * Keyframes are already encoded (Phase 2).
   * One HTTP/2 connection to Groq is opened at startup and kept warm every 20 s, so no TLS handshake happens during a turn.
   * Piper is warmed up at startup.
   * VLM thinking is off, and replies are capped at 1–2 short sentences.
4. **Context.**
   * The last 6 turns of text history are kept.
   * Only the current turn's images are sent, which bounds tokens.
   * The prompt states each image's age ("image 1: 2.1 s ago … the last image is the live view").

**Measuring.** Every turn logs a `turn_metrics` record with: STT, keyframe selection, VLM time to first token, first speakable chunk, first TTS chunk, and **TTFAB**. TTFAB is the time from `speech_end` to the first audio frame written to the socket. Each record also has TTFAB measured from when the voice actually stopped, the speculative head start, and the API-reported prompt tokens. The browser measures its own TTFAB too and sends it back as a `client_metric`.

---

## Phase 4: barge-in (interruptions)

**Detection** runs on every 32 ms microphone frame, in the same task as the VAD, while the agent is talking:

* A frame counts toward an interruption if **(a)** Silero's speech probability is ≥ 0.6 and **(b)** it is loud enough.
* "Loud enough" means at least −34 dBFS, and more than 2× the **predicted echo** of the agent's own voice.
* 96 ms (3 frames) of such frames confirm a barge-in.
* This is stricter than normal turn-taking, so coughs and clicks don't stop the agent.

**Echo guard (`server/app/echo.py`).** With loudspeakers, the agent's voice leaks back into the mic, and to a VAD it *is* speech.

* The server knows exactly which audio it sent and when playback started. It keeps a loudness envelope of that reference audio.
* For the last 2 s it correlates the mic loudness with the reference at every delay from 0 to 480 ms. This covers network, audio device and room.
* At the best-matching delay it fits the leak gain. This gives a prediction of how loud the echo is in each mic frame.
* **Headphones or good browser echo cancellation:** the mic doesn't follow the reference, so the learned leak is ≈ 0 and interrupting is easy.
* **Loud speakers:** only speech clearly louder than the echo interrupts.
* Utterances that start during agent speech and never pass the guard are treated as echo and ignored. They are not sent to speech-to-text as a "user turn".
* In testing, the estimator learned leak ≈ 0.30 and delay 32–64 ms on the simulated echo, which was 0.30 with 50 ms + network.

**Cancellation**, in order of urgency, called synchronously from the VAD task:

1. A `barge_in` stop message is put on a **priority queue** that overtakes queued audio and events.
2. The browser stops all scheduled audio sources immediately.
3. The interrupted turn's queued audio frames are **purged**, and the sender drops any that arrive late.
4. The VLM stream and TTS tasks are **cancelled**. The HTTP stream to Groq is closed.
5. **Context is kept honest.** The agent works out how much of its reply was actually heard (playback position at interruption). The history stores only that part, plus "[interrupted by the user]", so the next answer follows on correctly.

The user's interrupting speech carries on as a normal turn and is answered.

---

## Quick start

### Step 0: API key and voice (Phase 3)

1. Get a free key at https://console.groq.com (no card).
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY=...`.
3. Download the Piper voice once (about 60 MB): `python scripts/setup_models.py`. The Docker build does this for you.

### Option A: Docker (recommended)

```bash
docker compose up --build
```

Open **http://localhost:8000** in **Chrome**, click **Start mic + camera** and allow access.

### Option B: Local Python 3.10+

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn server.app.main:app --host 0.0.0.0 --port 8000
```

macOS and Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn server.app.main:app --host 0.0.0.0 --port 8000
```

> The page must be opened as `http://localhost:8000` (not your IP address). Browsers only allow camera and mic on `localhost` or `https`.

---

## Testing

### 1. Live, in the browser
Speak, pause and speak again. The badge switches to **speaking**, and the event log shows `speech_start` / `speech_end` with timings. The Transport panel shows RTT, frames per second, bitrate, drops and VAD inference time.

### 2. VAD precision (offline, labelled data)
```bash
python scripts/eval_vad.py            # current settings
python scripts/eval_vad.py --sweep    # compare 5 threshold settings
```
`tests/data/` holds 6 labelled files: clean, 20 dB SNR and 10 dB SNR, 48 utterances in total. They include non-speech distractors (beeps, keyboard clicks, knocks) that must **not** trigger a turn. Regenerate them with `scripts/make_test_audio.py` (needs `espeak-ng`).

To test your own voice, record a 16 kHz mono WAV, write `start_s,end_s` rows into a CSV with the same name, then run `python scripts/eval_vad.py my.wav`.

### 3. Frame filtering (Phase 2)
```bash
python scripts/eval_vision.py                       # synthetic labelled webcam stream, 3 x 2 min
python scripts/eval_vision.py --sheet kept.jpg      # + contact sheet of the kept keyframes
```
The synthetic stream (`scripts/synth_video.py`) has ground-truth scene labels. It shows objects being held up, removed, moved, swapped and relabelled, the light switching off and the background changing. It also includes nuisances that must **not** count as new information:
* sensor noise
* a person who sways constantly
* exposure flicker
* camera jitter
* a hand waving through the frame

To evaluate on **your own webcam**:
1. Start the server with `RECORD_FRAMES=1`, use the page, then stop.
2. Run `python scripts/eval_vision.py --frames logs/frames/<session_id> --sheet kept.jpg`.

### 4. End-to-end latency and visual-verbal accuracy (Phase 3, server running)
```bash
python scripts/bench_e2e.py                 # 8 scenarios x 3 repeats = 24 runs, about 4 minutes
python scripts/bench_e2e.py --repeats 5     # more runs for tighter percentiles
```
Each run opens a fresh session. It streams a synthetic camera scene with **known** content and a **spoken question** (`tests/data/questions/*.wav`), then waits for the spoken answer.

Scenarios: a red cup, a box labelled MILK, a bottle labelled OIL, a blue ball, three objects to count, lights off. Two scenarios **change the scene while the question is being asked** ("what am I holding now?", "what did I show you first, and what now?"), which tests the Phase 2 buffering.

The script prints TTFAB p50/p90/p95/max (server-side, client-side, and from the end of the voice), a stage breakdown, and accuracy per scenario. It saves `logs/bench-<time>.md`, which is ready to paste into a report. Run the server with `SAVE_TURN_IMAGES=1` to also keep the exact images the model saw for each turn.

### 5. Barge-in (Phase 4, server running)
```bash
python scripts/bench_bargein.py               # 10 interrupt + 5 echo-only runs, simulated speakers (echo -10 dB)
python scripts/bench_bargein.py --echo 0      # headphones
python scripts/bench_bargein.py --echo 0.6    # very loud speakers
```
The script simulates a user with **loudspeakers**: the agent's audio is mixed back into the microphone with a 50 ms delay.

* **Interrupt runs:** the user speaks over the answer. The script measures:
  * detection time
  * confirmed → stop sent / received
  * user onset → playback stopped
  * stale audio after the stop
  * generation cancellation time
  * whether the interruption is answered afterwards
* **Echo-only runs:** nobody interrupts, so any barge-in is a false positive.

### 6. Profile report from real use
```bash
python scripts/report_metrics.py --last 1     # e.g. right after recording your demo
```
This aggregates `logs/session-*.jsonl` into p50/p90/p95 tables: TTFAB, stage breakdown, barge-in, and pipeline health.

### 7. Transport robustness (with the server running)
```bash
python scripts/ws_simulator.py                    # 1 simulated client, real-time
python scripts/ws_simulator.py --sessions 5       # 5 clients at once
python scripts/ws_simulator.py --chaos            # + malformed messages
python scripts/ws_simulator.py --reconnects 10    # abrupt disconnects
```
The simulator also streams the synthetic webcam video and follows the server's `video_rate` requests. For each turn it prints how many images were selected, their tokens, the naive token count and the selection time.

---

## Phase 1 results

Measured on a 2-vCPU cloud Linux machine, CPU only. Re-run on your machine and update this table.

**VAD (`eval_vad.py`, default config, 48 labelled utterances, 6 files)**

| Condition | Precision | Recall | F1 | Turns detected | False turns | Median start delay | Median end-of-turn delay |
|---|---|---|---|---|---|---|---|
| Clean | 0.994 | 0.984 | 0.989 | 16/16 | 0 | 97 ms | 336 ms |
| 20 dB SNR | 0.991 | 0.981 | 0.986 | 16/16 | 0 | 95 ms | 326 ms |
| 10 dB SNR | 0.983 | 0.972 | 0.977 | 16/16 | 0 | 94 ms | 354 ms |
| **All** | **0.990** | **0.979** | **0.984** | **48/48** | **0** | 97 ms | 336 ms (p95 404) |

VAD inference cost: about **0.15 ms per 32 ms frame**, under 0.5% of one CPU core.

**Transport (`ws_simulator.py`)**

* 3 concurrent clients, each streaming 29 s of audio plus 5 fps video, with about 2% malformed messages injected (`--chaos`).
  * Every client received audio at the full 31 frames/s with 0 audio frames dropped.
  * All 8 turns were detected per client, identical across clients.
  * Malformed messages were reported as errors and the sessions kept running.
  * Local round-trip time was about 1.5 ms median.
* 10 abrupt disconnect/reconnect cycles: 10/10 OK, and `/health` returned to 0 active sessions.
* Real Chrome with a WAV file as the fake microphone (44.1 kHz → 16 kHz in the worklet): every utterance was detected, with no JS errors.

**Note on end-of-turn delay.** The silence wait (`VAD_MIN_SILENCE_MS`, default 320 ms) is a deliberate trade-off. A lower value responds faster but risks cutting users off mid-sentence. TTFAB in Phase 3 is measured from the `speech_end` event, and this delay is reported separately.

## Phase 2 results

Measured with `eval_vision.py` on 3 synthetic streams of 2 min each at 5 fps: 1,800 frames, 57 distinct scenes and 58 simulated user turns.

**Frame filter**

| Metric | Result |
|---|---|
| Frames dropped | **96.3%** (66 keyframes kept from 1,800 frames) |
| Scene recall (scenes that got a keyframe) | **55 / 57 = 96.5%** |
| Change latency (scene stable → keyframe) | median **200 ms**, p95 400 ms |
| Redundant keyframes | 16.7%. Most are intentional "sharper copy" replacements; they cost encode time only, not model tokens |
| Analysis cost | 2.8 ms per frame |
| Encode cost | 3.0 ms per keyframe |
| Total filter CPU | **1.4% of one core** |

The 2 missed scenes are a thin purple bottle that ended up in a "change" frame taken at the very end of the motion, and an object removed while the lights were off (very low contrast).

**Information kept vs tokens, per user turn**

| Method | Current scene correct | Scenes in turn covered | Image tokens / turn | Tokens vs all frames |
|---|---|---|---|---|
| All frames in the turn | 100% | 100% | 37,959 | 100% |
| Uniform 1 fps | 91.4% | 95.7% | 8,263 | 21.8% |
| Single snapshot at end of speech | 91.4% | 71.6% | 2,048 | 5.4% |
| **Ours (≤3 diverse keyframes)** | **94.8%** | **96.6%** | **3,708** (1.8 images) | **9.8%** |

* **Against uniform 1 fps:** ours covers more of what was shown, with **55% fewer image tokens**. Uniform 1 fps would also exceed Groq's limit of 3 images per request on any turn longer than 3 s.
* **Against a single snapshot:** ours covers 25 percentage points more, and gets the current scene right more often. It only adds a second image when the scene actually changed during the turn.
* **Selection time:** about 1–3 ms per session on a 2-vCPU machine, and up to about 15 ms with two simulated sessions sharing the CPU.

Image tokens use Groq's documented fixed cost of **2,048 tokens per image** for `qwen/qwen3.8-27b` (`VISION_TOKENS_PER_IMAGE`; set it to 0 for a size-based estimate). Phase 3 logs the real prompt-token count from the API for every turn.

A sample of kept keyframes is in `docs/phase2_keyframes_sample.jpg`.


---

## Phase 3 results

**Mock mode (measured here; no API key, espeak voice).** Model latencies are simulated: speech-to-text 180 ms, VLM first token 250 ms.

| Run | TTFAB p50 | p95 | From voice end p50 | Speculative head start | Framework overhead |
|---|---|---|---|---|---|
| `bench_e2e.py`, 8 runs | 290 ms | 305 ms | 611 ms | 193 ms | < 10 ms |

Framework overhead is everything that isn't model time: VAD, keyframe selection, queues, WebSocket, chunking. TTFAB here is 180 + 287 (first speakable chunk) + 11 (TTS) − 193 (head start) ≈ 285 ms, against 290 ms measured.

**Real models:** run `python scripts/bench_e2e.py` with your key and paste `logs/bench-<time>.md` here. TTFAB will mostly depend on your network round-trip time to Groq. The server logs this at startup and `/health` shows it.

---

## Phase 4 results

Measured with `bench_bargein.py` in mock mode. Barge-in timing doesn't depend on the models: it is VAD + queues + WebSocket + browser.

| Condition | Interruptions caught | User onset → playback stopped (p50 / p95) | Confirmed → stopped at client (p50 / p95) | False barge-ins |
|---|---|---|---|---|
| Speakers, echo −10 dB (20 runs, 8 echo-only) | **12/12** | **98 / 100 ms** | **0.6 / 1.0 ms** | **0 / 20** |
| Headphones, no echo (9 runs) | 6/6 | 66 / 67 ms | < 1 ms | 0 / 9 |
| Very loud speakers, echo −4 dB (9 runs) | 5/6 | 419 / 956 ms | < 2 ms | 0 / 9 |

* **0 stale audio frames** played after a stop, in every run.
* When the model was still generating (5 runs), VLM + TTS were fully cancelled within **0.6 ms** of the decision.
* The interruption was answered afterwards in every detected case.
* **Real Chrome:** confirmed → audio silent in **43 ms**. 40 ms of that is the audio device's own output latency (`AudioContext.outputLatency`). The stop call itself takes 0.1 ms.
* **Very loud speakers:** the user is barely louder than the echo, so detection waits for a syllable that is clearly above it. This is the deliberate trade-off: never interrupting yourself matters more than speed in that setting. Browser echo cancellation or headphones avoid it.
* The 150 ms requirement is met for cancellation (confirmed → playback stopped and generation cancelled: < 2 ms + network one-way). It is also met end to end from the user's first syllable in normal conditions (≈ 66–100 ms).

## Final optimisations summary

| Where | Optimisation | Effect |
|---|---|---|
| Ingestion | 16 kHz PCM16 in 32 ms frames from an AudioWorklet; single-writer sender; bounded queues with drop-oldest | No blocking, 0 audio drops under load |
| VAD | Silero ONNX directly (no PyTorch), hysteresis, pre-roll | 0.15 ms per frame, F1 0.98 |
| Vision | DCT-scaled JPEG decode, shift-tolerant grid diff, settle and sharpest-frame logic, adaptive capture fps | 96% of frames dropped at 1.4% CPU |
| Vision → model | Pre-encoded keyframes; ≤ 3 diverse images per turn | 55% fewer tokens than 1 fps sampling |
| Turn-taking | Speculative start at 128 ms of silence, gated audio | About 190 ms hidden |
| Inference | Warm HTTP/2 connection with keepalive, thinking off, short-answer prompt, streaming | No TLS on the critical path |
| Speech out | Early first chunk (3–8 words), sentence chunks after; TTS overlapped with generation; 100 ms frames; 20 ms jitter buffer | First audio after the first clause, not the full reply |
| Barge-in | Priority queue, purge, task cancel, delay-estimating echo guard | < 2 ms to stop; 0 false interruptions |

---

## Configuration

Copy `.env.example` to `.env`. Every VAD value can be tuned with no code changes:

| Variable | Default | Meaning |
|---|---|---|
| `VAD_START_THRESHOLD` | 0.5 | probability needed to count as speech |
| `VAD_END_THRESHOLD` | 0.35 | probability below which counts as silence |
| `VAD_MIN_SPEECH_MS` | 96 | speech needed before `speech_start` fires |
| `VAD_MIN_SILENCE_MS` | 320 | silence needed before `speech_end` fires |
| `VAD_PRE_ROLL_MS` | 256 | audio kept from before speech start |
| `VISION_CHANGE_THRESHOLD` | 8 | local change (grey levels) that counts as new information |
| `VISION_BRIGHT_THRESHOLD` | 25 | overall brightness change that counts (light on/off) |
| `VISION_SETTLE_THRESHOLD` / `_FRAMES` | 6 / 2 | how calm, and for how many frames, before keeping |
| `VISION_MAX_SETTLE_MS` | 800 | keep the sharpest frame if motion never stops |
| `VISION_MAX_IMAGES` | 3 | most images sent to the model per turn |
| `VISION_MAX_SIDE` | 512 | longest side of images sent to the model |
| `VISION_FPS_HIGH` / `_LOW` / `_STATIC_AFTER_S` | 5 / 2 / 3 | adaptive capture rate |
| `RECORD_FRAMES` | 0 | `1` saves every received frame to `logs/frames/` for offline eval |
| `GROQ_API_KEY` | – | enables real models (otherwise mock mode) |
| `STT_MODEL` / `VLM_MODEL` | whisper-large-v3-turbo / qwen/qwen3.8-27b | Groq model IDs |
| `VLM_REASONING_EFFORT` | none | turns Qwen "thinking" off |
| `VLM_MAX_TOKENS` | 150 | reply length cap |
| `VAD_SPECULATIVE_MS` | 128 | silence before the reply pipeline starts early (0 = off) |
| `TTS_VOICE` | piper en_US-lessac-medium | path to a Piper `.onnx` voice |
| `TTS_FIRST_MIN_WORDS` / `_MAX_WORDS` | 3 / 8 | how early the first audio chunk is cut |
| `SAVE_TURN_IMAGES` | 0 | `1` saves the images sent to the VLM each turn |
| `BARGE_IN` | 1 | `0` disables interruptions |
| `BARGE_THRESHOLD` / `BARGE_MIN_MS` | 0.6 / 96 | speech confidence and duration needed to interrupt |
| `BARGE_MIN_RMS` | 0.02 | minimum loudness (≈ −34 dBFS) to interrupt |
| `BARGE_ECHO_GUARD` / `_GAIN` | 1 / 2.0 | echo guard on; user must be this many times louder than the predicted echo |
| `BARGE_ECHO_WINDOW_MS` | 480 | largest echo delay searched (raise it for a remote server with high network latency) |

## Project layout

```
server/app/
  main.py        FastAPI app: /ws, /health, serves the client
  session.py     per-connection pipeline (receiver, vad, video, sender, logger, stats)
  vad.py         Silero ONNX wrapper + streaming segmenter
  vision.py      FrameFilter, KeyframeBuffer, per-turn selection (Phase 2)
  agent.py       speculative turns, streaming VLM -> chunker -> TTS, metrics (Phase 3); barge-in handling (Phase 4)
  echo.py        reference-based echo estimate for barge-in (Phase 4)
  llm.py         Groq client (Whisper STT + Qwen VLM, warm HTTP/2) and mock client
  tts.py         Piper (local) and espeak TTS
  events.py      async publish/subscribe EventBus
  protocol.py    binary message format
  metrics.py     JSONL session logs
  config.py      settings (env overridable)
server/models/silero_vad.onnx   Silero VAD v5 (MIT licence)
client/          index.html, app.js, audio-worklet.js, style.css
scripts/         eval_vad.py, eval_vision.py, bench_e2e.py, bench_bargein.py, report_metrics.py,
                 ws_simulator.py, setup_models.py,
                 synth_video.py, make_test_audio.py, make_questions.py
docs/            phase2_keyframes_sample.jpg
tests/data/      labelled VAD test audio; questions/ = spoken benchmark questions
logs/            session-<id>.jsonl (one line per event)
```

## Troubleshooting

* **No camera or mic prompt:** use `http://localhost:8000`, not `127.0.0.1` or a LAN IP, and use Chrome or Edge.
* **"Address already in use":** another program has port 8000. Use `--port 8001` and open that port instead.
* **The agent interrupts itself:** the echo guard should prevent this. If it still happens with very loud speakers, turn the volume down, use headphones, or raise `BARGE_ECHO_GAIN` to 3.
* **The agent won't stop when you talk over it:** speak up a little, or lower `BARGE_ECHO_GAIN` to 1.5. With headphones you can set `BARGE_ECHO_GUARD=0`.
* **Header shows "MOCK MODE":** `GROQ_API_KEY` isn't set. Check that `.env` is in the project root and restart the server.
* **"Piper voice not found":** run `python scripts/setup_models.py`.
* **Groq `429` errors:** you've hit the free-tier rate limit. Increase `--gap` in `bench_e2e.py` or wait a minute.
