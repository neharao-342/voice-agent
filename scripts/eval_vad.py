"""Offline VAD evaluation: runs the exact same segmenter the server uses over
labelled WAV files and reports precision / recall / F1 and timing.

    python scripts/eval_vad.py                         # all files in tests/data
    python scripts/eval_vad.py --sweep                 # try several threshold settings
    python scripts/eval_vad.py my_voice.wav            # your own recording (needs my_voice.csv next to it)

Label CSV format:  start_s,end_s  (one row per utterance; header row optional)
Record your own with Audacity at 16 kHz mono and write the start/end times by hand.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.app.config import settings  # noqa: E402
from server.app.vad import FRAME, FRAME_MS, SileroModel, SileroVAD, VADSegmenter  # noqa: E402


def load_labels(p: Path) -> list[tuple[float, float]]:
    rows = []
    with p.open() as f:
        for r in csv.reader(f):
            try:
                rows.append((float(r[0]), float(r[1])))
            except (ValueError, IndexError):
                continue   # header
    return rows


def load_audio(p: Path) -> np.ndarray:
    audio, sr = sf.read(p, dtype="int16")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 16000:
        sys.exit(f"{p}: expected 16 kHz audio, got {sr} Hz (convert with: ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)")
    return audio


def run(audio: np.ndarray, model: SileroModel, cfg) -> tuple[list[tuple], list[float], float]:
    """Returns predicted segments [(start_ms, end_ms, start_detected_ms, end_detected_ms)], probs, ms/frame."""
    vad, seg = SileroVAD(model), VADSegmenter(cfg)
    segs, probs, cur = [], [], None
    run.pauses, run.resumes, run.pause_lat = 0, 0, []
    t0 = time.perf_counter()
    for i in range(len(audio) // FRAME):
        frame = audio[i * FRAME:(i + 1) * FRAME]
        p = vad.prob(frame.astype(np.float32) / 32768.0)
        probs.append(p)
        for ev in seg.process(frame.tobytes(), p):
            if ev.kind == "speech_start":
                cur = (ev.audio_ms, ev.detected_audio_ms)
            elif ev.kind == "speech_pause":
                run.pauses += 1
                run.pause_lat.append(ev.detection_delay_ms)
            elif ev.kind == "speech_resume":
                run.resumes += 1
            elif cur:
                segs.append((cur[0], ev.audio_ms, cur[1], ev.detected_audio_ms))
                cur = None
    if cur:   # still speaking at end of file
        end = len(audio) * 1000 // 16000
        segs.append((cur[0], end, cur[1], end))
    ms_per_frame = (time.perf_counter() - t0) * 1000 / max(1, len(probs))
    return segs, probs, ms_per_frame


def score(segs, labels, n_frames):
    gt = np.zeros(n_frames, bool)
    pr = np.zeros(n_frames, bool)
    for a, b in labels:
        gt[int(a * 1000 // FRAME_MS): int(np.ceil(b * 1000 / FRAME_MS))] = True
    for s, e, *_ in segs:
        pr[s // FRAME_MS: int(np.ceil(e / FRAME_MS))] = True
    tp = int((gt & pr).sum()); fp = int((~gt & pr).sum()); fn = int((gt & ~pr).sum())

    # turn level: match each labelled utterance to predicted segments that overlap it
    hits = 0; splits = 0; start_lat = []; end_lat = []; used = set()
    for a, b in labels:
        a_ms, b_ms = a * 1000, b * 1000
        ov = [i for i, (s, e, *_) in enumerate(segs) if s < b_ms and e > a_ms]
        if ov:
            hits += 1
            splits += len(ov) - 1
            used.update(ov)
            start_lat.append(segs[ov[0]][2] - a_ms)      # when speech_start fired vs true start
            end_lat.append(segs[ov[-1]][3] - b_ms)       # when speech_end fired vs true end
    false_turns = len([i for i in range(len(segs)) if i not in used])
    return dict(tp=tp, fp=fp, fn=fn, utts=len(labels), hits=hits, splits=splits,
                false_turns=false_turns, start_lat=start_lat, end_lat=end_lat)


def summarise(name: str, results: list[dict], ms_per_frame: float) -> dict:
    tp = sum(r["tp"] for r in results); fp = sum(r["fp"] for r in results); fn = sum(r["fn"] for r in results)
    prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    utts = sum(r["utts"] for r in results); hits = sum(r["hits"] for r in results)
    sl = [x for r in results for x in r["start_lat"]]; el = [x for r in results for x in r["end_lat"]]
    return dict(name=name, precision=prec, recall=rec, f1=f1, turns_detected=f"{hits}/{utts}",
                false_turns=sum(r["false_turns"] for r in results), splits=sum(r["splits"] for r in results),
                start_ms_median=st.median(sl) if sl else float("nan"),
                end_ms_median=st.median(el) if el else float("nan"),
                end_ms_p95=float(np.percentile(el, 95)) if el else float("nan"),
                ms_per_frame=ms_per_frame)


def print_table(rows: list[dict]) -> None:
    cols = ["name", "precision", "recall", "f1", "turns_detected", "false_turns", "splits",
            "start_ms_median", "end_ms_median", "end_ms_p95", "ms_per_frame"]
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else (f"{v:.0f}" if isinstance(v, float) else str(v))
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--sweep", action="store_true", help="compare several VAD settings")
    args = ap.parse_args()

    files = args.files or sorted((ROOT / "tests" / "data").glob("*.wav"))
    if not files:
        sys.exit("no wav files found")
    model = SileroModel(settings.vad_model_path)
    data = [(f, load_audio(f), load_labels(f.with_suffix(".csv"))) for f in files]

    configs = [("current", settings.vad)]
    if args.sweep:
        base = settings.vad
        configs = [
            ("start.4/end.25/sil256", replace(base, start_threshold=0.4, end_threshold=0.25, min_silence_ms=256)),
            ("start.5/end.35/sil320", replace(base, start_threshold=0.5, end_threshold=0.35, min_silence_ms=320)),
            ("start.6/end.45/sil320", replace(base, start_threshold=0.6, end_threshold=0.45, min_silence_ms=320)),
            ("start.5/end.35/sil480", replace(base, start_threshold=0.5, end_threshold=0.35, min_silence_ms=480)),
            ("start.7/end.5/sil320", replace(base, start_threshold=0.7, end_threshold=0.5, min_silence_ms=320)),
        ]

    for cname, cfg in configs:
        print(f"\n=== VAD config: {cname}  ({cfg})")
        rows, groups = [], {}
        pauses = resumes = 0
        for f, audio, labels in data:
            segs, probs, mspf = run(audio, model, cfg)
            pauses += run.pauses
            resumes += run.resumes
            r = score(segs, labels, len(probs))
            rows.append(summarise(f.stem, [r], mspf))
            groups.setdefault(f.stem.split("_")[0], []).append((r, mspf))
        for g, items in groups.items():
            rows.append(summarise(f"ALL[{g}]", [i[0] for i in items], st.mean(i[1] for i in items)))
        all_r = [r for items in groups.values() for r, _ in items]
        rows.append(summarise("ALL", all_r, st.mean(r["ms_per_frame"] for r in rows)))
        print_table(rows)
        if pauses:
            print(f"speculative early starts (speech_pause): {pauses}, of which cancelled because the user "
                  f"kept talking (speech_resume): {resumes} ({100 * resumes / pauses:.1f}%)")
    print("\nstart_ms = how long after true speech onset speech_start fired (includes min_speech_ms confirmation)")
    print("end_ms   = how long after true speech end speech_end fired (= turn-end latency, ~min_silence_ms)")


if __name__ == "__main__":
    main()
