"""Synthesise the spoken benchmark questions (tests/data/questions/*.wav) with espeak-ng.
The WAVs are already in the repo; you only need this to change or add questions.

    python scripts/make_questions.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "data" / "questions"

QUESTIONS = {
    "q_cup_colour": "What colour is the cup I am holding?",
    "q_box_label": "What does the label on the box say?",
    "q_bottle_text": "What is written on the bottle?",
    "q_ball_colour": "What colour is the ball?",
    "q_count": "How many objects are on the desk in front of me?",
    "q_holding_now": "What am I holding now?",
    "q_first_then_now": "What did I show you first, and what am I showing you now?",
    "q_light": "Is the room bright, or is it dark right now?",
}


def main():
    if not shutil.which("espeak-ng"):
        sys.exit("espeak-ng not found (the WAVs are already in tests/data/questions)")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in QUESTIONS.items():
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "q.wav"
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "155", "-w", str(p), text], check=True)
            a, sr = sf.read(p, dtype="float32")
        n = int(round(len(a) * 16000 / sr))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
        idx = np.where(np.abs(a) > 0.02)[0]
        a = a[idx[0]: idx[-1] + 1]
        a = 0.6 * a / np.abs(a).max()
        sf.write(OUT / f"{name}.wav", a, 16000, subtype="PCM_16")
        print(f"{name}.wav  {len(a) / 16000:.2f}s  {text}")
    (OUT / "questions.json").write_text(json.dumps(QUESTIONS, indent=2))


if __name__ == "__main__":
    main()
