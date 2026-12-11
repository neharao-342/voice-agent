"""Phase 3: pipelined streaming inference (STT -> VLM -> TTS), one Agent per session.

Latency tricks, in order of impact:

1. Speculative start. The VAD fires speech_pause after VAD_SPECULATIVE_MS (128 ms) of silence,
   well before it is sure the turn is over (speech_end at 320 ms). The whole pipeline starts at
   speech_pause. Its audio output is held behind a gate until speech_end confirms the turn;
   if the user keeps talking (speech_resume) the speculative turn is cancelled.
   -> ~190 ms of the end-of-turn silence wait is hidden.
2. Streaming everywhere. VLM tokens stream in; the text is cut into chunks (the FIRST chunk
   early, after a few words or the first comma) and each chunk is synthesised while the VLM
   keeps generating. Audio is sent in 100 ms frames as soon as a chunk is synthesised.
3. Nothing slow on the critical path: keyframes were encoded in Phase 2, the HTTP/2 connection
   to Groq is pre-opened and kept warm, the TTS model is pre-warmed, VLM "thinking" is off.

Every stage is timed; a "ttfab" event goes to the client the moment the first audio frame is
written to the socket, and a full "turn_metrics" record is logged when the turn finishes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque

import numpy as np
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .config import Settings, TTSConfig
from .llm import StreamStats

if TYPE_CHECKING:
    from .session import Session

log = logging.getLogger("agent")

SYSTEM_PROMPT = (
    "You are a friendly real-time voice assistant that can see the user through their webcam. "
    "You receive one or more camera images with each message, oldest first; the LAST image is the "
    "live view right now, earlier ones show what happened while the user was talking. "
    "Your reply is converted to speech, so: answer in one or two short sentences, start with the "
    "direct answer, use plain words only (no lists, markdown, emojis or stage directions). "
    "Mention colours, text and objects precisely when they matter. If something isn't visible, say so briefly."
)

# Whisper tends to invent these on very short noise bursts.
HALLUCINATIONS = {"thank you", "thank you.", "thanks for watching", "thanks for watching!", "you", "bye",
                  "bye.", ".", "okay.", "so", "uh", "um"}


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_#`~>|]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class ThinkFilter:
    """Drops <think>...</think> blocks from a token stream, in case a model emits reasoning
    in the content even though thinking is turned off (it must never be spoken)."""

    def __init__(self) -> None:
        self.buf = ""
        self.inside = False

    def feed(self, delta: str) -> str:
        self.buf += delta
        out = []
        while self.buf:
            if self.inside:
                end = self.buf.find("</think>")
                if end < 0:
                    self.buf = self.buf[-8:]          # keep a tail in case the tag is split
                    return "".join(out)
                self.buf = self.buf[end + 8:]
                self.inside = False
            else:
                start = self.buf.find("<think>")
                if start < 0:
                    keep = 0                          # hold back a possible partial "<think" at the end
                    for k in range(1, 7):
                        if "<think>".startswith(self.buf[-k:]):
                            keep = k
                    out.append(self.buf[:len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep:]
                    return "".join(out)
                out.append(self.buf[:start])
                self.buf = self.buf[start + 7:]
                self.inside = True
        return "".join(out)


class Chunker:
    """Cuts a token stream into speakable pieces. The first piece is cut as early as possible
    (first comma/full stop after >= first_min words, or hard cut at first_max words) because it
    decides time-to-first-audio; later pieces follow sentence boundaries for natural prosody."""

    _PUNCT = re.compile(r"[.!?,;:](?=\s)")
    _WORD = re.compile(r"\S+\s+")

    def __init__(self, cfg: TTSConfig):
        self.cfg = cfg
        self.buf = ""
        self.first = True

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while (c := self._cut()) is not None:
            if c:
                out.append(c)
        return out

    def flush(self) -> list[str]:
        rest = clean_for_speech(self.buf)
        self.buf = ""
        return [rest] if rest else []

    def _cut(self) -> str | None:
        if self.first:
            min_w, max_w, puncts = self.cfg.first_chunk_min_words, self.cfg.first_chunk_max_words, ".!?,;:"
        else:
            min_w, max_w, puncts = 4, self.cfg.chunk_max_words, ".!?;:"
        for m in self._PUNCT.finditer(self.buf):
            if m.group() in puncts and len(self.buf[:m.end()].split()) >= min_w:
                return self._emit(m.end())
        ends = [m.end() for m in self._WORD.finditer(self.buf)]   # positions after complete words
        if len(ends) > max_w:
            return self._emit(ends[max_w - 1])
        return None

    def _emit(self, pos: int) -> str:
        chunk = clean_for_speech(self.buf[:pos])
        self.buf = self.buf[pos:]
        self.first = False
        return chunk


@dataclass
class Turn:
    id: int
    audio: bytes
    speculative: bool
    t_pipeline_start: float          # perf_counter seconds
    voice_start_t: float
    voice_end_t: float               # when the user's voice actually stopped (server clock)
    gate: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    confirmed_t: float | None = None  # speech_end time
    transcript: str = ""
    spoken: list[str] = field(default_factory=list)
    m: dict = field(default_factory=dict)
    first_audio_t: float | None = None
    audio_s: float = 0.0             # seconds of audio sent so far
    chunk_durs: list[float] = field(default_factory=list)   # audio seconds per spoken chunk
    ref_env: list[float] = field(default_factory=list)      # RMS of the sent audio per 32 ms (echo reference)
    interrupted: bool = False

    def playing_until(self) -> float:
        """Estimated time (server clock) at which the client finishes playing this turn's audio."""
        return (self.first_audio_t or 0.0) + self.audio_s + 0.1


class Agent:
    def __init__(self, session: "Session", llm, tts, cfg: Settings):
        self.s = session
        self.bus = session.bus
        self.llm = llm
        self.tts = tts
        self.cfg = cfg
        self.history: deque[tuple[str, str]] = deque(maxlen=cfg.llm.history_turns)
        self.pending: Turn | None = None     # speculative, waiting for speech_end
        self.active: Turn | None = None      # confirmed, generating / speaking
        self.next_id = 1
        self.counters = dict(turns=0, speculative=0, spec_cancelled=0, skipped=0, failed=0, barge_ins=0)
        session.on_first_audio = self._on_first_audio

    # ------------------------------------------------------------------ event loop
    async def run(self) -> None:
        q = self.bus.subscribe({"speech_pause", "speech_resume", "speech_end"})
        while True:
            ev = await q.get()
            if ev.name == "speech_pause":
                if self.cfg.vad.speculative_ms > 0:
                    self._start_turn(ev, speculative=True)
            elif ev.name == "speech_resume":
                if self.pending:
                    self.counters["spec_cancelled"] += 1
                    self._cancel(self.pending, "user kept talking")
                    self.pending = None
            elif ev.name == "speech_end":
                if self.pending:                       # the early start was right: release it
                    self._confirm(self.pending, ev.t)
                else:
                    self._start_turn(ev, speculative=False)

    def _start_turn(self, ev, speculative: bool) -> None:
        if self.pending:
            self._cancel(self.pending, "superseded")
        turn = Turn(self.next_id, ev.data["audio"], speculative, time.perf_counter(),
                    voice_start_t=self.s.turn_start_t,
                    voice_end_t=ev.t - ev.data.get("detect_delay_ms", 0) / 1000)
        self.next_id += 1
        if speculative:
            self.counters["speculative"] += 1
        turn.task = asyncio.create_task(self._run_turn(turn), name=f"turn-{turn.id}")
        self.pending = turn
        self.s.log.write("turn_pipeline_start", turn_id=turn.id, speculative=speculative)
        if not speculative:
            self._confirm(turn, ev.t)

    def _confirm(self, turn: Turn, t: float) -> None:
        if self.active and self.active is not turn:
            self._cancel(self.active, "new user turn")
        self.pending = None
        self.active = turn
        turn.confirmed_t = t
        self.counters["turns"] += 1
        turn.m["spec_lead_ms"] = round((t - turn.t_pipeline_start) * 1000, 1)
        self.bus.publish("turn_start", turn_id=turn.id, speculative=turn.speculative,
                         spec_lead_ms=turn.m["spec_lead_ms"])
        turn.gate.set()

    def echo_reference(self, t: float) -> tuple[int, int, list[float]] | None:
        """(turn id, playback position in 32 ms frames, reference loudness envelope) of the agent audio
        that may be echoing into the mic at server time t; None if nothing is playing."""
        turn = self.active
        if turn is None or turn.first_audio_t is None or not turn.ref_env:
            return None
        return turn.id, int((t - turn.first_audio_t) / 0.032), turn.ref_env

    def agent_speaking(self) -> bool:
        """True while the active turn is generating or its audio is (probably) still playing."""
        t = self.active
        if t is None:
            return False
        if t.task and not t.task.done():
            return True
        return t.first_audio_t is not None and time.perf_counter() < t.playing_until()

    def _cancel(self, turn: Turn, reason: str) -> None:
        if turn is self.active and not self.agent_speaking():
            return                                      # already finished and played out: nothing to stop
        if turn.task and not turn.task.done():
            turn.task.cancel()
        self.s.cancel_audio(turn.id)
        self.s.log.write("turn_cancel", turn_id=turn.id, reason=reason, confirmed=turn.confirmed_t is not None)
        if turn.confirmed_t is not None:               # the client only knows about confirmed turns
            self.bus.publish("turn_cancelled", turn_id=turn.id, reason=reason)

    # ------------------------------------------------------------------ barge-in (Phase 4)
    def on_barge_in(self, onset_audio_ms: int, detect_ms: int, rms: float, echo_floor: float,
                    echo_coupling: float = 0.0, echo_lag_ms: int = 0) -> None:
        """Called synchronously from the VAD worker the moment a barge-in is confirmed.
        Order matters for speed: (1) stop message jumps the send queue, (2) queued audio is purged,
        (3) generation is cancelled; bookkeeping happens after."""
        turn = self.active
        if turn is None or not self.agent_speaking():
            return
        t_dec = time.perf_counter()
        turn.interrupted = True
        self.counters["barge_ins"] += 1
        played_s = max(0.0, t_dec - turn.first_audio_t - 0.02) if turn.first_audio_t else 0.0
        m = {"turn_id": turn.id, "onset_audio_ms": onset_audio_ms, "detect_ms": detect_ms,
             "played_s": round(played_s, 2), "rms": rms, "echo_floor": echo_floor,
             "echo_coupling": echo_coupling, "echo_lag_ms": echo_lag_ms}

        def on_sent(t_sent: float) -> None:
            m["decision_to_sent_ms"] = round((t_sent - t_dec) * 1000, 2)

        # 1) tell the browser to stop playback NOW (overtakes queued audio and events)
        self.s.send_priority(json.dumps({"type": "barge_in", "turn_id": turn.id, "decision_wall_ms": time.time() * 1000,
                                         "detect_ms": detect_ms, "played_s": m["played_s"]}), on_sent)
        # 2) drop this turn's audio that hasn't been sent yet
        m["frames_purged"] = self.s.cancel_audio(turn.id)
        # 3) stop generation (VLM stream + TTS)
        generating = bool(turn.task and not turn.task.done())
        if generating:
            turn.task.cancel()
        m["was_generating"] = generating
        # remember only what the user actually heard, so the next reply has the right context
        heard = self._heard_text(turn, played_s)
        self.history.append((turn.transcript, (heard + " ... [interrupted by the user]").strip()))
        self.active = None
        self.s.log.write("barge_in", **m)
        asyncio.get_running_loop().create_task(self._barge_metrics(turn, t_dec, m))

    async def _barge_metrics(self, turn: Turn, t_dec: float, m: dict) -> None:
        if turn.task:
            try:
                await asyncio.wait_for(asyncio.shield(turn.task), timeout=2)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        m["generation_cancelled_ms"] = round((time.perf_counter() - t_dec) * 1000, 2)
        await asyncio.sleep(0.05)                         # let the sender report decision_to_sent_ms
        self.bus.publish("barge_metrics", **m)

    @staticmethod
    def _heard_text(turn: Turn, played_s: float) -> str:
        out, t = [], 0.0
        for chunk, dur in zip(turn.spoken, turn.chunk_durs):
            if t + dur <= played_s:
                out.append(chunk)
            elif t < played_s:                              # partly heard: keep the proportional share of words
                words = chunk.split()
                out.append(" ".join(words[:max(1, int(len(words) * (played_s - t) / dur))]))
            t += dur
        return " ".join(out)

    # ------------------------------------------------------------------ one turn
    async def _run_turn(self, turn: Turn) -> None:
        m = turn.m
        tts_task: asyncio.Task | None = None
        try:
            t = time.perf_counter()
            text = await self.llm.transcribe(turn.audio)
            m["stt_ms"] = round((time.perf_counter() - t) * 1000, 1)
            if not self._valid(text, len(turn.audio)):
                await turn.gate.wait()
                self.counters["skipped"] += 1
                self.bus.publish("turn_skipped", turn_id=turn.id, transcript=text)
                return
            turn.transcript = text

            t = time.perf_counter()
            kfs = await self.s.vision_for_turn(t)
            m["vision_ms"] = round((time.perf_counter() - t) * 1000, 1)
            m["images"] = len(kfs)
            m["image_tokens_est"] = sum(k.tokens for k in kfs)
            if self.cfg.save_turn_images:                 # debugging / report evidence: what the VLM saw
                d = self.cfg.log_dir / "turn_images" / self.s.id
                d.mkdir(parents=True, exist_ok=True)
                for i, k in enumerate(kfs):
                    (d / f"turn{turn.id:03d}_img{i + 1}_kf{k.id}_{k.reason}.jpg").write_bytes(k.jpeg)
            messages = self._messages(text, kfs)

            text_q: asyncio.Queue[str | None] = asyncio.Queue()
            tts_task = asyncio.create_task(self._speak(turn, text_q))
            chunker = Chunker(self.cfg.tts)
            think = ThinkFilter()
            stats = StreamStats()
            t_llm = time.perf_counter()
            reply = []
            try:
                async for delta in self.llm.chat_stream(messages, stats):
                    if "llm_ttft_ms" not in m and stats.ttft_ms is not None:
                        m["llm_ttft_ms"] = round(stats.ttft_ms, 1)
                    delta = think.feed(delta)
                    if not delta:
                        continue
                    reply.append(delta)
                    for c in chunker.feed(delta):
                        m.setdefault("first_text_chunk_ms", round((time.perf_counter() - t_llm) * 1000, 1))
                        text_q.put_nowait(c)
                for c in chunker.flush():
                    m.setdefault("first_text_chunk_ms", round((time.perf_counter() - t_llm) * 1000, 1))
                    text_q.put_nowait(c)
            finally:
                text_q.put_nowait(None)
            m["llm_ttft_ms"] = round(stats.ttft_ms, 1) if stats.ttft_ms is not None else None
            m["llm_total_ms"] = round(stats.total_ms, 1)
            m["prompt_tokens"] = stats.prompt_tokens
            m["completion_tokens"] = stats.completion_tokens
            await tts_task

            if not turn.interrupted:
                self.history.append((text, " ".join(turn.spoken)))
            self._finish_metrics(turn)
            self.bus.publish("turn_metrics", turn_id=turn.id, transcript=text,
                             reply="".join(reply).strip(), **m)
        except asyncio.CancelledError:
            if tts_task and not tts_task.done():
                tts_task.cancel()
            raise
        except Exception as e:
            self.counters["failed"] += 1
            log.exception("turn %s failed", turn.id)
            if tts_task and not tts_task.done():
                tts_task.cancel()
            if turn.confirmed_t is not None or turn.gate.is_set():
                self.bus.publish("error", reason=f"turn {turn.id} failed: {e}")
            self.s.log.write("turn_error", turn_id=turn.id, error=repr(e))

    async def _speak(self, turn: Turn, text_q: asyncio.Queue) -> None:
        m = turn.m
        sr = self.tts.sample_rate
        first = True
        while (chunk := await text_q.get()) is not None:
            t = time.perf_counter()
            pcm = await asyncio.to_thread(self.tts.synth, chunk)
            synth_ms = round((time.perf_counter() - t) * 1000, 1)
            m.setdefault("tts_chunks_ms", []).append(synth_ms)
            if first:
                m["tts_first_ms"] = synth_ms
                m["first_audio_ready_ms"] = round((time.perf_counter() - turn.t_pipeline_start) * 1000, 1)
                m["first_chunk_text"] = chunk
            await turn.gate.wait()                 # speculative turns wait here for speech_end
            if first:
                self.bus.publish("transcript", turn_id=turn.id, text=turn.transcript)
                self.bus.publish("audio_start", turn_id=turn.id, sample_rate=sr)
                first = False
            if turn.interrupted:
                return
            self.s.send_audio(turn.id, pcm, sr, self.cfg.tts.out_chunk_ms)
            x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
            fl = max(1, int(sr * 0.032))
            nfr = len(x) // fl
            if nfr:
                turn.ref_env.extend(np.sqrt((x[:nfr * fl].reshape(nfr, fl) ** 2).mean(axis=1)).tolist())
            turn.audio_s += len(pcm) / 2 / sr
            turn.chunk_durs.append(len(pcm) / 2 / sr)
            turn.spoken.append(chunk)
            self.bus.publish("assistant_text", turn_id=turn.id, text=chunk)
        if not first:
            self.bus.publish("audio_end", turn_id=turn.id)

    # ------------------------------------------------------------------ helpers
    def _on_first_audio(self, turn_id: int, t: float) -> None:
        """Called by the session's sender the moment the first audio frame of a turn hits the socket."""
        turn = self.active if self.active and self.active.id == turn_id else None
        if turn is None or turn.first_audio_t is not None:
            return
        turn.first_audio_t = t
        m = turn.m
        m["ttfab_ms"] = round((t - turn.confirmed_t) * 1000, 1)
        m["ttfab_from_voice_end_ms"] = round((t - turn.voice_end_t) * 1000, 1)
        self.bus.publish("ttfab", turn_id=turn_id, speculative=turn.speculative,
                         **{k: m.get(k) for k in ("ttfab_ms", "ttfab_from_voice_end_ms", "spec_lead_ms", "stt_ms",
                                                   "vision_ms", "llm_ttft_ms", "first_text_chunk_ms",
                                                   "tts_first_ms", "first_audio_ready_ms", "images")})

    def _finish_metrics(self, turn: Turn) -> None:
        m = turn.m
        m["speculative"] = turn.speculative
        m["voice_ms"] = round((turn.voice_end_t - turn.voice_start_t) * 1000) if turn.voice_start_t else None
        m["provider"] = self.llm.name
        m["tts_engine"] = self.tts.name

    def _valid(self, text: str, n_bytes: int) -> bool:
        t = text.strip().lower()
        if len(t) < 2:
            return False
        return not (n_bytes / 32000 < 1.2 and t in HALLUCINATIONS)

    def _messages(self, text: str, kfs: list) -> list[dict]:
        now = time.perf_counter()
        content: list[dict] = []
        for k in kfs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{k.b64}"}})
        if kfs:
            ages = "; ".join(f"image {i + 1}: {max(0.0, now - k.t):.1f}s ago" for i, k in enumerate(kfs))
            desc = f"[Camera, oldest first: {ages}. The last image is the live view.]"
        else:
            desc = "[No camera image available.]"
        content.append({"type": "text", "text": f"{desc}\nUser said: {text}"})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in self.history:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a or "(interrupted)"})
        msgs.append({"role": "user", "content": content})
        return msgs
