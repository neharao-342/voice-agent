"""Build a labelled VAD test set with known speech start/end times.

Uses espeak-ng to synthesise sentences, places them between random silences,
then adds noise at several SNRs plus non-speech distractors (beeps, clicks,
knocks) that the VAD must NOT trigger on.

Output: tests/data/<name>.wav (16 kHz mono PCM16) + tests/data/<name>.csv (start_s,end_s)

The generated files are already in the repo; you only need this script
(and espeak-ng installed) if you want to regenerate or extend them.
    python scripts/make_test_audio.py
"""
from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
OUT = Path(__file__).resolve().parents[1] / "tests" / "data"

SENTENCES = [
    "What am I holding in my hand right now?",
    "Can you tell me what colour this cup is?",
    "Describe what you can see behind me.",
    "How many fingers am I holding up?",
    "Read the text on this page for me please.",
    "Is the light in the room on or off?",
    "What is the brand of this bottle?",
    "Okay, and what about the object on the left?",
    "Wait, stop, I meant the other one.",
    "Thanks, that is really helpful.",
    "Hello there.",
    "Yes.",
]
VOICES = ["en-us", "en-gb", "en-us+f3", "en-gb+m3", "en-us+f2"]


def tts(text: str, voice: str, speed: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.wav"
        subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-w", str(p), text], check=True)
        audio, sr = sf.read(p, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # resample to 16 kHz (linear interpolation is fine for test data)
    n = int(round(len(audio) * SR / sr))
    audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    # trim leading/trailing silence so labels are tight
    env = np.abs(audio)
    idx = np.where(env > 0.02)[0]
    audio = audio[idx[0]: idx[-1] + 1]
    return 0.6 * audio / (np.abs(audio).max() + 1e-9)


def distractor(rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["beep", "clicks", "knock"])
    if kind == "beep":
        t = np.arange(int(0.3 * SR)) / SR
        return 0.3 * np.sin(2 * np.pi * rng.choice([440, 880, 1000]) * t).astype(np.float32)
    if kind == "clicks":                                   # keyboard-like
        x = np.zeros(int(0.8 * SR), np.float32)
        for pos in rng.integers(0, len(x) - 200, 8):
            x[pos: pos + 200] += (rng.standard_normal(200) * np.exp(-np.arange(200) / 30) * 0.5).astype(np.float32)
        return x
    x = np.zeros(int(0.6 * SR), np.float32)                # knock: two low thumps
    for pos in (0, int(0.25 * SR)):
        t = np.arange(1600) / SR
        x[pos: pos + 1600] += (0.6 * np.sin(2 * np.pi * 90 * t) * np.exp(-t * 40)).astype(np.float32)
    return x


def build(name: str, seed: int, snr_db: float | None, n_utts: int = 8) -> None:
    rng = np.random.default_rng(seed)
    parts, labels, pos = [], [], 0

    def add(x: np.ndarray) -> None:
        nonlocal pos
        parts.append(x)
        pos += len(x)

    add(np.zeros(int(rng.uniform(0.8, 1.5) * SR), np.float32))
    for i in range(n_utts):
        if rng.random() < 0.4:                              # a non-speech distractor before this turn
            add(distractor(rng))
            add(np.zeros(int(rng.uniform(0.4, 0.8) * SR), np.float32))
        s = tts(SENTENCES[rng.integers(len(SENTENCES))], VOICES[rng.integers(len(VOICES))],
                int(rng.integers(140, 190)))
        labels.append((pos / SR, (pos + len(s)) / SR))
        add(s)
        add(np.zeros(int(rng.uniform(0.7, 2.0) * SR), np.float32))   # gap between turns
    audio = np.concatenate(parts)

    if snr_db is not None:                                  # white + low-frequency hum noise
        speech_power = np.mean(np.concatenate([audio[int(a * SR): int(b * SR)] for a, b in labels]) ** 2)
        noise = rng.standard_normal(len(audio)).astype(np.float32)
        noise += 2 * np.sin(2 * np.pi * 50 * np.arange(len(audio)) / SR).astype(np.float32)
        noise *= np.sqrt(speech_power / (10 ** (snr_db / 10)) / np.mean(noise ** 2))
        audio = audio + noise
    audio = np.clip(audio, -1, 1)

    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / f"{name}.wav", audio, SR, subtype="PCM_16")
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s"])
        w.writerows([(round(a, 3), round(b, 3)) for a, b in labels])
    print(f"wrote {name}.wav  ({len(audio) / SR:.1f}s, {len(labels)} utterances, SNR={snr_db})")


if __name__ == "__main__":
    if not shutil.which("espeak-ng"):
        sys.exit("espeak-ng not found. The test files are already in tests/data, so you only need it to regenerate.")
    build("clean_01", 1, None)
    build("clean_02", 2, None)
    build("snr20_01", 3, 20)
    build("snr20_02", 4, 20)
    build("snr10_01", 5, 10)
    build("snr10_02", 6, 10)
