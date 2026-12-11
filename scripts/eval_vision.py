"""Phase 2 evaluation: compute saved vs. visual information kept.

    python scripts/eval_vision.py                     # synthetic labelled stream, 3 seeds x 2 minutes
    python scripts/eval_vision.py --frames logs/frames/<session_id>   # your own recorded webcam frames
    python scripts/eval_vision.py --sheet out.jpg     # also save a contact sheet of the kept keyframes

Synthetic metrics (ground truth known):
  keep rate          kept keyframes / frames received
  scene recall       distinct scenes that got at least one keyframe showing them
  change latency     time from a scene becoming stable to its keyframe
  redundant keeps    keyframes that added nothing (same scene again, or a blurry transition frame)
Per-turn metrics (200 simulated user turns, compared against baselines):
  current-scene acc  the images sent include what the camera shows at the end of the turn
  window coverage    share of scenes visible during the turn that the images cover
  tokens / turn      estimated image tokens sent to the VLM
"""
from __future__ import annotations

import argparse
import io
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from server.app.config import settings  # noqa: E402
from server.app.vision import FrameFilter, KeyframeBuffer, estimate_tokens  # noqa: E402

CFG = settings.vision


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def make_turns(duration: float, rnd: np.random.Generator, n_max: int = 1000):
    turns, t = [], 2.0
    while t < duration - 1 and len(turns) < n_max:
        d = rnd.uniform(1.5, 5.0)
        if t + d > duration:
            break
        turns.append((t, t + d))
        t += d + rnd.uniform(1.0, 4.0)
    return turns


def run_synthetic(seed: int, seconds: float, sheet: list | None):
    from synth_video import generate
    frames, scenes = generate(seconds=seconds, fps=CFG.fps_high, seed=seed)
    times = np.array([f[0] for f in frames])
    labels = np.array([f[2] for f in frames])
    full_tokens = estimate_tokens(640, 480, CFG.patch_px, CFG.tokens_per_image)

    flt = FrameFilter(CFG, make_thumbs=False)
    buf = KeyframeBuffer(CFG.buffer_size)
    turns = make_turns(seconds, np.random.default_rng(seed + 100))
    turn_i = 0
    kept_info = []        # (t, label, reason)
    per_turn = {"ours": [], "snapshot": [], "uniform_1fps": [], "all_frames": []}

    def label_at(t: float) -> int:
        return int(labels[np.searchsorted(times, t + 1e-6) - 1])

    def evaluate_turn(ts: float, te: float, sel_labels: list[int], tokens: int):
        idx = np.where((times >= ts) & (times <= te))[0]
        lab = labels[idx]
        vals, counts = np.unique(lab[lab >= 0], return_counts=True)
        visible = {int(v) for v, c in zip(vals, counts) if c >= 2}     # on screen >= 0.4 s
        stable_now = [int(x) for x in lab[::-1] if x >= 0]
        current = stable_now[0] if stable_now else -1
        visible.add(current)
        cov = len(visible & set(sel_labels)) / len(visible)
        return dict(current_ok=current in sel_labels, coverage=cov, tokens=tokens)

    for t, jpeg, lab, _ in frames:
        kf = flt.process(t, jpeg)
        if kf:
            buf.add(kf)
            kept_info.append((kf.t, label_at(kf.t), kf.reason))
            if sheet is not None:
                sheet.append((kf, label_at(kf.t)))
        while turn_i < len(turns) and turns[turn_i][1] <= t:
            ts, te = turns[turn_i]
            kf2 = flt.flush()
            if kf2:
                buf.add(kf2)
                kept_info.append((kf2.t, label_at(kf2.t), kf2.reason))
            sel = buf.select_for_turn(ts, te, CFG.max_images_per_turn, CFG.lookback_s, CFG.change_threshold)
            per_turn["ours"].append(evaluate_turn(ts, te, [label_at(k.t) for k in sel], sum(k.tokens for k in sel)))
            # baselines
            last = int(labels[np.searchsorted(times, te + 1e-6) - 1])
            per_turn["snapshot"].append(evaluate_turn(ts, te, [last], full_tokens))
            idx = np.where((times >= ts) & (times <= te))[0]
            per_turn["all_frames"].append(evaluate_turn(ts, te, [int(labels[i]) for i in idx], full_tokens * len(idx)))
            u = idx[:: int(CFG.fps_high)]
            per_turn["uniform_1fps"].append(evaluate_turn(ts, te, [int(labels[i]) for i in u],
                                                          estimate_tokens(512, 384, CFG.patch_px, CFG.tokens_per_image) * len(u)))
            turn_i += 1

    # scene-level metrics
    seg_starts = {}
    for i, l in enumerate(labels):
        if l >= 0 and l not in seg_starts:
            seg_starts[int(l)] = times[i]
    seg_len = {int(l): (labels == l).sum() / CFG.fps_high for l in seg_starts}
    real_scenes = [s for s in seg_starts if seg_len[s] >= 1.0]
    first_keep = {}
    redundant = 0
    seen = set()
    for t, l, reason in kept_info:
        if l < 0 or (l in seen and reason != "heartbeat"):
            redundant += 1
        if l >= 0 and l not in first_keep:
            first_keep[l] = t
        seen.add(l)
    lat = [(first_keep[s] - seg_starts[s]) * 1000 for s in real_scenes if s in first_keep]
    return dict(
        frames=len(frames), kept=len(kept_info), scenes=len(real_scenes),
        recalled=sum(1 for s in real_scenes if s in first_keep), redundant=redundant,
        latency=lat, reasons=[r for _, _, r in kept_info], per_turn=per_turn,
        analyze_ms=flt.analyze_ms, encode_ms=flt.encode_ms, turns=len(turns),
        missed=[(s, scenes[s].describe()) for s in real_scenes if s not in first_keep],
    )


def run_folder(folder: Path, sheet: list | None):
    files = sorted(folder.glob("*.jpg"))
    if not files:
        sys.exit(f"no .jpg files in {folder}")
    flt = FrameFilter(CFG, make_thumbs=False)
    kept = []
    for f in files:
        # file names: <index>_<ms>.jpg (written by the server with RECORD_FRAMES=1)
        try:
            t = int(f.stem.split("_")[1]) / 1000
        except (IndexError, ValueError):
            t = len(kept) / CFG.fps_high
        kf = flt.process(t, f.read_bytes())
        if kf:
            kept.append(kf)
            if sheet is not None:
                sheet.append((kf, None))
    print(f"\nRecorded frames: {folder}")
    print(f"  frames received : {len(files)}")
    print(f"  keyframes kept  : {len(kept)}  (keep rate {pct(len(kept) / len(files))})")
    reasons = [k.reason for k in kept]
    print("  reasons         : " + ", ".join(f"{r}={reasons.count(r)}" for r in sorted(set(reasons))))
    print(f"  analysis cost   : {st.mean(flt.analyze_ms):.2f} ms/frame (max {max(flt.analyze_ms):.2f})")
    if flt.encode_ms:
        print(f"  encode cost     : {st.mean(flt.encode_ms):.2f} ms per keyframe")


def save_sheet(items: list, path: Path) -> None:
    items = items[:48]
    cols = 6
    rows = math.ceil(len(items) / cols)
    tw, th = 213, 170
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for i, (kf, lab) in enumerate(items):
        im = Image.open(io.BytesIO(kf.jpeg))
        im.thumbnail((tw - 6, th - 26))
        x, y = (i % cols) * tw, (i // cols) * th
        sheet.paste(im, (x + 3, y + 3))
        d.text((x + 4, y + th - 20), f"#{kf.id} {kf.t:.1f}s {kf.reason}" + (f" s{lab}" if lab is not None else ""),
               fill=(255, 255, 255))
    sheet.save(path, quality=85)
    print(f"\ncontact sheet of kept keyframes -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, help="folder of recorded JPEG frames")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--sheet", type=Path, help="save contact sheet of kept keyframes")
    a = ap.parse_args()
    sheet = [] if a.sheet else None

    if a.frames:
        run_folder(a.frames, sheet)
        if sheet:
            save_sheet(sheet, a.sheet)
        return

    print(f"Vision config: {CFG}\n")
    t0 = time.perf_counter()
    results = [run_synthetic(s, a.seconds, sheet if s == 0 else None) for s in range(a.seeds)]
    print(f"(generated + evaluated {a.seeds} x {a.seconds:.0f}s streams in {time.perf_counter() - t0:.1f}s)\n")

    frames = sum(r["frames"] for r in results); kept = sum(r["kept"] for r in results)
    scenes = sum(r["scenes"] for r in results); rec = sum(r["recalled"] for r in results)
    red = sum(r["redundant"] for r in results)
    lat = [x for r in results for x in r["latency"]]
    an = [x for r in results for x in r["analyze_ms"]]; en = [x for r in results for x in r["encode_ms"]]
    reasons = [x for r in results for x in r["reasons"]]

    print("FRAME FILTER")
    print(f"  frames received        {frames}  ({a.seeds} x {a.seconds:.0f}s @ {CFG.fps_high:g} fps)")
    print(f"  keyframes kept         {kept}  -> keep rate {pct(kept / frames)}, i.e. {pct(1 - kept / frames)} of frames dropped")
    print(f"  scene recall           {rec}/{scenes} = {pct(rec / scenes)}")
    print(f"  redundant keeps        {red}/{kept} = {pct(red / max(1, kept))}")
    print(f"  change latency         median {st.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms")
    print("  keep reasons           " + ", ".join(f"{r}={reasons.count(r)}" for r in sorted(set(reasons))))
    print(f"  analysis cost          {st.mean(an):.2f} ms/frame (p95 {np.percentile(an, 95):.2f})")
    print(f"  encode cost            {st.mean(en):.2f} ms per keyframe (paid once, not at turn time)")
    load = (sum(an) + sum(en)) / (a.seeds * a.seconds * 1000)
    print(f"  filter CPU load        {pct(load)} of one core at {CFG.fps_high:g} fps (analysis + keyframe encoding)")
    missed = [m for r in results for m in r["missed"]]
    if missed:
        print("  missed scenes          " + "; ".join(f"s{s}: {d}" for s, d in missed[:5]))

    print(f"\nPER-TURN CONTEXT ({sum(r['turns'] for r in results)} simulated user turns)")
    print(f"  {'method':<16}{'current-scene acc':>19}{'window coverage':>17}{'tokens/turn':>13}{'vs all frames':>15}")
    base = st.mean(x["tokens"] for r in results for x in r["per_turn"]["all_frames"])
    for m in ["all_frames", "uniform_1fps", "snapshot", "ours"]:
        rows = [x for r in results for x in r["per_turn"][m]]
        acc = st.mean(x["current_ok"] for x in rows); cov = st.mean(x["coverage"] for x in rows)
        tok = st.mean(x["tokens"] for x in rows)
        print(f"  {m:<16}{pct(acc):>19}{pct(cov):>17}{tok:>13.0f}{pct(tok / base):>15}")
    print("\n  all_frames   = every frame during the turn at 640x480 (max information, max cost)")
    print("  uniform_1fps = one 512px frame per second of the turn")
    print("  snapshot     = the single frame at the moment the user stops (typical prompt-time approach)")
    print(f"  ours         = <= {CFG.max_images_per_turn} pre-encoded {CFG.max_side}px keyframes chosen for diversity")

    if sheet:
        save_sheet(sheet, a.sheet)


if __name__ == "__main__":
    main()
