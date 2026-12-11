"""Local text-to-speech (runs on your CPU, free, no network).

PiperTTS   Piper neural TTS (ONNX). Default voice en_US-lessac-medium (22.05 kHz).
           Download once:  python scripts/setup_models.py
EspeakTTS  espeak-ng fallback (robotic, but tiny and instant) if Piper isn't set up.

One engine instance is shared by all sessions. synth() is blocking, so callers run it
in a worker thread (asyncio.to_thread); ONNX Runtime sessions are thread-safe.
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import time
import wave

import numpy as np

from .config import TTSConfig

log = logging.getLogger("tts")


class PiperTTS:
    name = "piper"

    def __init__(self, cfg: TTSConfig):
        try:
            from piper_tts import PiperVoice, SynthesisConfig   # piper-tts >= 1.9
        except ImportError:
            from piper import PiperVoice, SynthesisConfig       # older piper-tts
        self.voice = PiperVoice.load(str(cfg.voice))
        self.sample_rate = int(self.voice.config.sample_rate)
        self.syn_config = SynthesisConfig(length_scale=cfg.length_scale)

    def synth(self, text: str) -> bytes:
        return b"".join(c.audio_int16_bytes for c in self.voice.synthesize(text, syn_config=self.syn_config))


class EspeakTTS:
    name = "espeak"
    sample_rate = 22050

    def __init__(self, cfg: TTSConfig):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            raise RuntimeError("espeak-ng not found")
        self.speed = int(175 / cfg.length_scale)

    def synth(self, text: str) -> bytes:
        out = subprocess.run([self.exe, "-v", "en-us", "-s", str(self.speed), "--stdout", text],
                             capture_output=True, check=True).stdout
        with wave.open(io.BytesIO(out)) as w:
            sr, pcm = w.getframerate(), w.readframes(w.getnframes())
        if sr != self.sample_rate:
            x = np.frombuffer(pcm, np.int16).astype(np.float32)
            n = int(len(x) * self.sample_rate / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
            pcm = x.astype(np.int16).tobytes()
        return pcm


def load_tts(cfg: TTSConfig):
    engine = cfg.engine
    if engine == "auto":
        engine = "piper" if cfg.voice.exists() else "espeak"
    if engine == "piper":
        if not cfg.voice.exists():
            raise RuntimeError(f"Piper voice not found at {cfg.voice}. Run: python scripts/setup_models.py")
        tts = PiperTTS(cfg)
    elif engine == "espeak":
        try:
            tts = EspeakTTS(cfg)
        except RuntimeError:
            raise RuntimeError("No TTS available. Run `python scripts/setup_models.py` to download the "
                               "Piper voice (recommended), or install espeak-ng.") from None
    else:
        raise RuntimeError(f"unknown TTS_ENGINE {engine!r}")
    t0 = time.perf_counter()
    tts.synth("Warming up.")            # first ONNX run is slow; do it before any user is waiting
    log.info("TTS %s ready (%d Hz), warm-up %.0f ms", tts.name, tts.sample_rate, (time.perf_counter() - t0) * 1000)
    return tts
