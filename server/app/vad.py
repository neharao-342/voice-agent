"""Silero VAD (ONNX, CPU) plus a streaming segmenter that turns per-frame
speech probabilities into clean speech_start / speech_end events.

No PyTorch needed: we call the ONNX model directly with onnxruntime.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import VADConfig

SR = 16000
FRAME = 512            # samples per frame (32 ms)
FRAME_MS = FRAME * 1000 // SR
CONTEXT = 64           # Silero v5 expects the last 64 samples of the previous frame prepended


class SileroModel:
    """One ONNX session, shared by all connections (it is stateless; state lives in SileroVAD)."""

    def __init__(self, path: Path, threads: int = 1):
        if not Path(path).exists():
            raise FileNotFoundError(f"VAD model not found at {path}. Run: python scripts/download_models.py")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(SR, dtype=np.int64)

    def run(self, x: np.ndarray, state: np.ndarray) -> tuple[float, np.ndarray]:
        out, new_state = self.session.run(None, {"input": x, "state": state, "sr": self._sr})
        return float(out[0, 0]), new_state


class SileroVAD:
    """Per-connection VAD state (recurrent state + 64-sample context)."""

    def __init__(self, model: SileroModel):
        self.model = model
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def prob(self, frame_f32: np.ndarray) -> float:
        """frame_f32: 512 float32 samples in [-1, 1]. Returns speech probability 0..1."""
        if frame_f32.shape[-1] != FRAME:
            raise ValueError(f"expected {FRAME} samples, got {frame_f32.shape[-1]}")
        x = np.concatenate([self._context, frame_f32.reshape(1, FRAME)], axis=1)
        p, self._state = self.model.run(x, self._state)
        self._context = x[:, -CONTEXT:]
        return p


@dataclass
class VADEvent:
    kind: str                     # "speech_start" | "speech_pause" | "speech_resume" | "speech_end"
    audio_ms: int                 # position in the audio stream (ms) the event refers to
    detected_audio_ms: int        # position in the stream when we detected it
    wall_time: float = field(default_factory=time.perf_counter)
    audio: bytes | None = None    # speech_pause / speech_end: PCM16 of the utterance so far (with pre-roll)
    duration_ms: int = 0
    forced: bool = False          # speech_end caused by max_utterance_s

    @property
    def detection_delay_ms(self) -> int:
        return self.detected_audio_ms - self.audio_ms


class VADSegmenter:
    """State machine: SILENCE -> (enough speech frames) -> SPEECH -> (enough silence frames) -> SILENCE.

    Uses hysteresis (start/end thresholds) and minimum durations so that brief
    noises don't start a turn and brief pauses between words don't end one.
    """

    SILENCE, SPEECH = 0, 1

    def __init__(self, cfg: VADConfig):
        self.cfg = cfg
        self.min_speech_frames = max(1, cfg.min_speech_ms // FRAME_MS)
        self.min_silence_frames = max(1, cfg.min_silence_ms // FRAME_MS)
        # speculative pause must come before the real end-of-turn
        self.spec_frames = max(1, min(cfg.speculative_ms // FRAME_MS, self.min_silence_frames - 1)) \
            if cfg.speculative_ms > 0 else 0
        self.max_frames = int(cfg.max_utterance_s * 1000 // FRAME_MS)
        self.pre_roll = deque(maxlen=max(1, cfg.pre_roll_ms // FRAME_MS))
        self.reset()

    def reset(self) -> None:
        self.state = self.SILENCE
        self.frame_idx = 0
        self._candidate: list[bytes] = []
        self._candidate_start = 0
        self._utt: list[bytes] = []
        self._speech_start_ms = 0
        self._silence_run = 0
        self._last_speech_ms = 0
        self._paused = False
        self.pre_roll.clear()

    @property
    def in_speech(self) -> bool:
        return self.state == self.SPEECH

    def process(self, frame_pcm16: bytes, prob: float) -> list[VADEvent]:
        """Feed one 32 ms frame and its speech probability. Returns 0, 1 or 2 events."""
        events: list[VADEvent] = []
        t = self.frame_idx * FRAME_MS          # start time of this frame in the stream
        now = t + FRAME_MS                      # stream time once this frame has been received
        self.frame_idx += 1

        if self.state == self.SILENCE:
            if prob >= self.cfg.start_threshold:
                if not self._candidate:
                    self._candidate_start = t
                self._candidate.append(frame_pcm16)
                if len(self._candidate) >= self.min_speech_frames:
                    self.state = self.SPEECH
                    self._utt = list(self.pre_roll) + self._candidate
                    self._speech_start_ms = self._candidate_start
                    self._last_speech_ms = now
                    self._silence_run = 0
                    self._candidate = []
                    self.pre_roll.clear()
                    events.append(VADEvent("speech_start", self._speech_start_ms, now))
            else:
                # not enough consecutive speech: push candidate frames into pre-roll and keep listening
                for f in self._candidate:
                    self.pre_roll.append(f)
                self._candidate = []
                self.pre_roll.append(frame_pcm16)
            return events

        # SPEECH
        self._utt.append(frame_pcm16)
        if prob < self.cfg.end_threshold:
            self._silence_run += 1
            if self.spec_frames and self._silence_run == self.spec_frames and not self._paused:
                self._paused = True       # probably the end of the turn: start the reply early
                events.append(VADEvent("speech_pause", self._last_speech_ms, now, audio=b"".join(self._utt),
                                       duration_ms=self._last_speech_ms - self._speech_start_ms))
        else:
            self._silence_run = 0
            self._last_speech_ms = now
            if self._paused:              # user kept talking: the early start was wrong
                self._paused = False
                events.append(VADEvent("speech_resume", now, now))

        too_long = len(self._utt) >= self.max_frames
        if self._silence_run >= self.min_silence_frames or too_long:
            audio = b"".join(self._utt)
            events.append(VADEvent(
                "speech_end", self._last_speech_ms, now, audio=audio,
                duration_ms=self._last_speech_ms - self._speech_start_ms, forced=too_long and
                self._silence_run < self.min_silence_frames))
            self.state = self.SILENCE
            self._utt = []
            self._silence_run = 0
            self._paused = False
        return events
