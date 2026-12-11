# Real-Time Multimodal Voice Agent

A real-time voice and vision AI agent that streams microphone audio and webcam video from a browser to a Python server over WebSockets. It detects speech, selects useful visual frames, processes spoken questions, and generates spoken responses.

**Project status:** All four development phases have been implemented.

- **Phase 1:** Streaming audio/video ingestion and voice activity detection (VAD).
- **Phase 2:** Dynamic visual buffering, keyframe selection, and token optimisation.
- **Phase 3:** Pipelined streaming inference: speech-to-text → vision-language model → text-to-speech.
- **Phase 4:** Barge-in interruption handling and reference-based echo guard implementation.

> **Evaluation note:** Results below distinguish offline evaluations, simulated tests, and real-browser observations. Live barge-in performance has not yet been successfully verified end-to-end.

## Headline results

| Component | Verified result |
|---|---|
| VAD | F1 = **0.984**, 48/48 labelled speech turns detected |
| Visual filtering | **96.3%** of frames dropped |
| Scene detection | **96.5%** scene recall (55/57) |
| Visual context selection | **9.8%** of the all-frames image-token baseline |
| End-to-end benchmark | **8/8** scenarios completed successfully, one run each |
| WebSocket reconnect | **10/10** reconnect cycles successful |
| Phase 4 | Interruption and echo-guard logic implemented; live performance not yet verified |

---

## Architecture

The browser captures audio and video and sends them to a FastAPI server over a WebSocket. The server separates audio and video processing into asynchronous tasks.

### Main processing flow

1. **Audio ingestion:** The browser AudioWorklet converts microphone audio to 16 kHz mono PCM16 in 32 ms frames.
2. **Video ingestion:** Webcam frames are captured as JPEG images at an adaptive rate of 2–5 FPS.
3. **Speech detection:** Silero VAD detects speech starts, pauses, and ends.
4. **Visual filtering:** The FrameFilter detects meaningful scene changes and stores selected keyframes.
5. **Turn processing:** At the end of a speech turn, the server selects up to three useful images.
6. **Inference:** Whisper transcribes the audio, a vision-language model generates a response, and Piper synthesises speech.
7. **Audio delivery:** The server streams generated audio back to the browser.
8. **Interruption handling:** Phase 4 monitors microphone input while the agent is speaking and can cancel generation and queued audio when a barge-in is confirmed.

### Design principles

- **Decoupled stages:** Independent asyncio tasks communicate through queues and a publish/subscribe EventBus.
- **Single writer:** Only the sender task writes to the WebSocket.
- **Backpressure:** Audio queues are bounded; video retains the newest frame instead of accumulating a backlog.
- **Robustness:** Malformed messages are handled without crashing the session.
- **Reconnection:** The browser reconnects using exponential backoff.
- **Session logging:** Events and performance metrics are recorded in JSONL files.

### Wire protocol

Binary messages use the format:

`[1 byte type][float64 LE timestamp ms][payload]`

| Type | Direction | Payload |
|---|---|---|
| `0x01` | Client → server | PCM16 mono 16 kHz audio |
| `0x02` | Client → server | JPEG video frame |
| `0x03` | Server → client | PCM16 TTS audio |

Control events use JSON text messages.

---

## Phase 1: Audio/video ingestion and VAD

The first phase establishes real-time browser-to-server communication and reliable speech segmentation.

### Audio pipeline

- Browser AudioWorklet captures microphone audio.
- Audio is converted from the browser's input sample rate to 16 kHz.
- Audio is transmitted as PCM16 mono frames of 32 ms.
- A bounded queue prevents slow processing from blocking the WebSocket.

### Voice activity detection

Silero VAD v5 runs through ONNX Runtime on CPU.

The streaming segmenter uses:

- Speech-start threshold: 0.5.
- Speech-end threshold: 0.35.
- Minimum speech duration: 96 ms.
- Minimum silence duration: 320 ms.
- Pre-roll buffer: 256 ms.

Hysteresis prevents rapid switching between speech and silence. Pre-roll helps preserve the beginning of an utterance.

### Phase 1 evaluation

The offline evaluation used six labelled audio files across clean, 20 dB SNR, and 10 dB SNR conditions, with 48 speech turns in total.

| Metric | Result |
|---|---:|
| Precision | 0.990 |
| Recall | 0.979 |
| F1 | **0.984** |
| Speech turns detected | 48/48 |
| False turns | 0 |
| Median speech-start delay | 97 ms |
| Median end-of-turn delay | 336 ms |
| p95 end-of-turn delay | 404 ms |

The VAD inference cost was approximately 0.163 ms per 32 ms frame in the latest evaluation.

### Transport evaluation

Three concurrent simulated clients streamed audio and video with malformed messages injected.

- All clients detected their eight speech turns.
- No audio frames were dropped.
- Malformed messages were handled without terminating sessions.
- Ten abrupt reconnect cycles completed successfully.

---

## Phase 2: Dynamic visual buffering

Sending every webcam frame to a vision-language model would consume unnecessary bandwidth, tokens, and processing time.

Phase 2 introduces adaptive capture, frame filtering, keyframe buffering, and per-turn image selection.

### 1. Adaptive capture rate

The browser normally captures at up to 5 FPS.

- Static scenes can reduce the capture rate to 2 FPS.
- Scene changes and speech activity can increase it again.
- This reduces unnecessary image capture and transmission.

### 2. FrameFilter

The FrameFilter detects meaningful visual changes.

Its processing includes:

- Scaled JPEG decoding.
- YCbCr conversion and spatial pooling.
- Local grid-based comparison.
- Brightness-change detection.
- Colour-change detection.
- Shift tolerance for small camera movements.
- Adaptive noise thresholds.
- Frame settling and sharpness selection.

A scene change is not immediately treated as a final keyframe. The filter waits for the scene to settle, or selects a sharp frame if motion continues.

### 3. KeyframeBuffer

The buffer stores recent keyframes and encodes them when they are retained, avoiding unnecessary image processing at the end of a speech turn.

### 4. Per-turn selection

When a speech turn ends, the server:

1. Flushes any ongoing scene change.
2. Includes the newest keyframe.
3. Selects up to two additional diverse frames from the turn.
4. Avoids sending near-duplicate images.

This preserves useful visual context without sending every frame to the model.

### Phase 2 evaluation

The synthetic evaluation used three streams of two minutes each at 5 FPS.

| Metric | Result |
|---|---:|
| Frames received | 1,800 |
| Keyframes retained | 66 |
| Frames dropped | **96.3%** |
| Scene recall | **55/57 = 96.5%** |
| Redundant keyframes | 16.7% |
| Scene-change latency, median | 200 ms |
| Scene-change latency, p95 | 400 ms |
| Filter analysis time | 2.25 ms/frame |
| Filter analysis time, p95 | 2.82 ms |
| Keyframe encoding | 4.04 ms/keyframe |
| Filter CPU usage | 1.2% of one core |

Two scenes were missed: a thin purple bottle and an object removed while the lights were off.

### Visual information versus token usage

The following comparison uses the same 58 simulated user turns.

| Method | Current-scene accuracy | Turn coverage | Image tokens/turn |
|---|---:|---:|---:|
| All frames | 100% | 100% | 37,959 |
| Uniform 1 FPS | 91.4% | 95.7% | 8,263 |
| Single snapshot | 91.4% | 71.6% | 2,048 |
| **Our selection method** | **94.8%** | **96.6%** | **3,708** |

The selected keyframes used approximately 9.8% of the all-frames token baseline and approximately 55% fewer image tokens than uniform 1 FPS sampling.

A sample of retained keyframes is available in `docs/phase2_keyframes_sample.jpg`.

---

## Phase 3: Pipelined streaming inference

Phase 3 connects speech recognition, visual reasoning, and speech synthesis into a streaming response pipeline.

### Model components

| Stage | Component | Execution |
|---|---|---|
| Speech-to-text | Whisper | Groq API |
| Vision and reasoning | Qwen vision-language model | Groq API |
| Text-to-speech | Piper | Local CPU |

The project supports mock mode when a Groq API key is unavailable. In mock mode, inference stages are simulated, allowing offline testing of the application pipeline.

### Speculative processing

The system begins processing after a short speech pause rather than waiting for the complete end-of-turn silence interval.

- A speech pause can trigger speculative processing.
- Generated audio waits behind a gate until the turn is confirmed complete.
- If the user resumes speaking, speculative work is cancelled.

This overlaps some of the end-of-turn waiting time with model processing.

### Streaming response generation

- VLM output is streamed token by token.
- A chunker identifies an early speakable phrase.
- Piper synthesises each text chunk while generation continues.
- Audio is sent to the browser in small PCM frames.

### End-to-end evaluation

The benchmark used eight scenarios with one run each.

| Scenario | TTFAB |
|---|---:|
| Red cup | 575 ms |
| Milk box | 589 ms |
| Oil bottle | 556 ms |
| Blue ball | 502 ms |
| Count three | 826 ms |
| Lights off | 1,316 ms |
| Swap now | 810 ms |
| First then now | 1,185 ms |

All eight scenarios completed successfully in this benchmark run.

| Metric | Result |
|---|---:|
| Completed scenarios | 8/8 |
| TTFAB p50 | 700 ms |
| TTFAB p90 | 1,224 ms |
| TTFAB p95 | 1,270 ms |
| Maximum TTFAB | 1,316 ms |
| Median speculative head start | 190 ms |
| Mean images per turn | 1.25 |

TTFAB is measured from the server's `speech_end` event to the first audio frame written to the socket. The additional VAD silence wait is reported separately.

**Important:** These figures represent one benchmark run per scenario, not a statistically established accuracy or latency guarantee.

### Real-browser observation

A real Chrome interaction successfully identified an object held in front of the webcam and generated a spoken answer.

One observed turn recorded approximately:

- TTFAB: 968 ms from the server's speech-end event.
- STT: 267 ms.
- VLM time to first token: 603 ms.
- TTS first chunk: 270 ms.

These are observations from an individual interaction, not aggregate benchmark results.

---

## Phase 4: Barge-in and echo guard

Phase 4 implements interruption handling so a user can speak while the agent is generating or playing a response.

### Interruption detection

The system monitors microphone frames while the agent is speaking.

The implementation checks:

- Silero speech probability.
- Minimum microphone loudness.
- Loudness relative to predicted speaker echo.
- A minimum duration before confirming an interruption.

The configured minimum interruption duration is 96 ms.

### Reference-based echo guard

The agent's own playback can leak into the microphone, especially when loudspeakers are used.

The echo estimator uses previously transmitted audio as a reference:

1. It maintains a loudness envelope for the reference audio.
2. It compares microphone loudness against the reference across possible delays.
3. It estimates the echo delay and leakage gain.
4. It predicts how loud the agent's echo should be.
5. The interruption detector uses that prediction to distinguish likely user speech from playback leakage.

### Interruption cancellation

When a barge-in is confirmed, the implementation:

1. Sends a priority stop event to the browser.
2. Stops scheduled browser audio playback.
3. Purges queued audio.
4. Cancels the active response-generation task.
5. Cancels associated VLM and TTS work.
6. Records the portion of the response that was actually played.

### Phase 4 verification status

The interruption and echo-guard code is implemented, and offline VAD, vision, and transport evaluations have been completed.

However, a successful live barge-in measurement was not obtained during final verification. The live test encountered a Groq daily quota error before the interruption could be confirmed.

Therefore, this repository does **not** claim verified live interruption latency, zero false interruptions, or successful real-browser echo suppression.

The implementation should be evaluated using `scripts/bench_bargein.py` and a successful live browser test before publishing interruption performance figures.

---

## Quick start

### Requirements

- Python 3.10 or newer.
- Google Chrome or Microsoft Edge.
- Microphone and webcam.
- Groq API key for real STT and VLM inference.
- Piper voice model for local speech synthesis.

### Setup on Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/setup_models.py
copy .env.example .env
```

Open `.env` and configure:

```env
GROQ_API_KEY=your_api_key_here
```

Do not commit `.env` or publish API keys.

Start the server:

```powershell
uvicorn server.app.main:app --host 0.0.0.0 --port 8000
```

Open:

`http://localhost:8000`

Click **Start mic + camera** and grant browser permissions.

### Docker

```bash
docker compose up --build
```

Open `http://localhost:8000`.

---

## Testing and evaluation

### VAD

```bash
python scripts/eval_vad.py
python scripts/eval_vad.py --sweep
```

### Visual filtering

```bash
python scripts/eval_vision.py
python scripts/eval_vision.py --sheet kept.jpg
```

### End-to-end benchmark

With the server running and a working Groq API key:

```bash
python scripts/bench_e2e.py --repeats 1 --gap 60
```

### Barge-in benchmark

With the server running:

```bash
python scripts/bench_bargein.py
```

Run this benchmark successfully before reporting interruption performance.

### Transport robustness

```bash
python scripts/ws_simulator.py
python scripts/ws_simulator.py --sessions 3 --chaos
python scripts/ws_simulator.py --reconnects 10
```

### Session metrics

```bash
python scripts/report_metrics.py --last 1
```

---

## Project structure

```text
server/
  app/
    main.py
    session.py
    agent.py
    vad.py
    vision.py
    echo.py
    llm.py
    tts.py
    events.py
    protocol.py
    metrics.py
    config.py
  models/
    silero_vad.onnx
    piper/

client/
  index.html
  app.js
  audio-worklet.js
  style.css

scripts/
  eval_vad.py
  eval_vision.py
  bench_e2e.py
  bench_bargein.py
  report_metrics.py
  ws_simulator.py
  setup_models.py
  synth_video.py
  make_test_audio.py
  make_questions.py

docs/
  DEMO_SCRIPT.md
  phase2_keyframes_sample.jpg

tests/
  data/

logs/
```

---

## Limitations and future work

- Complete a successful live barge-in test in Chrome.
- Measure interruption latency under headphones and loudspeaker conditions.
- Verify false-interruption behaviour under real acoustic echo.
- Run repeated end-to-end benchmarks to obtain more reliable latency percentiles.
- Evaluate visual filtering under a broader range of real webcam conditions.
- Add more detailed browser screenshots and benchmark visualisations to the documentation.

---

## Technologies used

- Python and FastAPI
- WebSockets and asyncio
- JavaScript and AudioWorklet
- Silero VAD and ONNX Runtime
- Groq API for speech recognition and vision-language inference
- Piper TTS
- OpenCV and NumPy
- Docker

## Acknowledgements

The project uses Silero VAD, Piper TTS, and the Groq inference platform. Refer to their respective documentation and licences for model and software attribution.

