"""Profile report from real sessions: aggregates logs/session-*.jsonl into one markdown summary.

Use it after a live demo or after the benchmarks:
    python scripts/report_metrics.py                    # all session logs
    python scripts/report_metrics.py --last 1           # only the most recent session
Writes logs/profile-<time>.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def stats_row(label: str, xs: list) -> str:
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return f"| {label} | – | – | – | – | 0 |"
    a = np.array(xs, dtype=float)
    return (f"| {label} | {np.percentile(a, 50):.1f} | {np.percentile(a, 90):.1f} | {np.percentile(a, 95):.1f} | "
            f"{a.max():.1f} | {len(a)} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=0, help="only the N most recent sessions")
    a = ap.parse_args()
    files = sorted((ROOT / "logs").glob("session-*.jsonl"), key=lambda p: p.stat().st_mtime)
    if a.last:
        files = files[-a.last:]
    if not files:
        raise SystemExit("no logs/session-*.jsonl files yet: use the app or run a benchmark first")

    turns, barges, client, cancels, stats = [], [], [], [], []
    counts = dict(speech_end=0, echo_ignored=0, keyframe=0, visual_context=0, turn_skipped=0, turn_error=0)
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = e.get("event")
            if ev == "turn_metrics":
                turns.append(e)
            elif ev == "barge_metrics":
                barges.append(e)
            elif ev == "client_metric":
                client.append(e)
            elif ev == "turn_cancel":
                cancels.append(e)
            elif ev == "stats":
                stats.append(e)
            if ev in counts:
                counts[ev] += 1

    L = [f"# Profile report ({len(files)} sessions, {len(turns)} completed turns, {len(barges)} barge-ins)\n"]
    if turns:
        prov = turns[-1].get("provider")
        L.append(f"Provider: {prov}, TTS: {turns[-1].get('tts_engine')}\n")
    L.append("## Response latency (ms)\n")
    L.append("| Metric | p50 | p90 | p95 | max | n |")
    L.append("|---|---|---|---|---|---|")
    L.append(stats_row("**TTFAB** (speech_end → first audio byte sent)", [t.get("ttfab_ms") for t in turns]))
    L.append(stats_row("TTFAB measured in the browser", [c.get("ttfab_client_ms") for c in client
                                                         if c.get("ttfab_client_ms") is not None]))
    L.append(stats_row("From voice actually ending (incl. VAD silence wait)", [t.get("ttfab_from_voice_end_ms") for t in turns]))
    L.append(stats_row("Speculative head start", [t.get("spec_lead_ms") for t in turns]))
    L.append(stats_row("Speech-to-text", [t.get("stt_ms") for t in turns]))
    L.append(stats_row("Keyframe flush + selection", [t.get("vision_ms") for t in turns]))
    L.append(stats_row("VLM time to first token", [t.get("llm_ttft_ms") for t in turns]))
    L.append(stats_row("VLM → first speakable chunk", [t.get("first_text_chunk_ms") for t in turns]))
    L.append(stats_row("TTS first chunk", [t.get("tts_first_ms") for t in turns]))
    L.append(stats_row("VLM full reply", [t.get("llm_total_ms") for t in turns]))
    L.append("")
    if turns:
        tt = [t["ttfab_ms"] for t in turns if isinstance(t.get("ttfab_ms"), (int, float))]
        if tt:
            L.append(f"TTFAB under 500 ms: **{sum(x < 500 for x in tt)}/{len(tt)}**")
        pt = [t.get("prompt_tokens") for t in turns if t.get("prompt_tokens")]
        im = [t.get("images", 0) for t in turns]
        L.append(f"Images per turn: mean {np.mean(im):.2f}; estimated image tokens/turn: "
                 f"{np.mean([t.get('image_tokens_est', 0) for t in turns]):.0f}"
                 + (f"; prompt tokens (API) median {np.median(pt):.0f}" if pt else ""))
        L.append(f"Speculative turns: {sum(1 for t in turns if t.get('speculative'))}/{len(turns)}; "
                 f"speculative starts cancelled: {sum(1 for c in cancels if c.get('reason') == 'user kept talking')}")
    if barges:
        L.append("\n## Barge-in (ms)\n")
        L.append("| Metric | p50 | p90 | p95 | max | n |")
        L.append("|---|---|---|---|---|---|")
        L.append(stats_row("Speech onset → barge-in confirmed", [b.get("detect_ms") for b in barges]))
        L.append(stats_row("Confirmed → stop message sent", [b.get("decision_to_sent_ms") for b in barges]))
        cb = [c for c in client if c.get("kind") == "barge_in"]
        L.append(stats_row("Browser: stop message → playback stopped", [c.get("client_stop_ms") for c in cb]))
        L.append(stats_row("Browser: audio output latency (estimate)", [c.get("output_latency_ms") for c in cb]))
        L.append(stats_row("Confirmed → generation cancelled", [b.get("generation_cancelled_ms") for b in barges]))
        L.append(f"\nQueued audio frames purged: {sum(b.get('frames_purged') or 0 for b in barges)}; "
                 f"barge-ins during generation: {sum(1 for b in barges if b.get('was_generating'))}/{len(barges)}; "
                 f"echo utterances ignored: {counts['echo_ignored']}")
    if stats:
        L.append("\n## Pipeline health\n")
        L.append(f"- VAD inference: mean {np.mean([s.get('vad_ms_mean', 0) for s in stats]):.2f} ms/frame, "
                 f"max {max(s.get('vad_ms_max', 0) for s in stats):.2f}")
        L.append(f"- Frame filter: mean {np.mean([s.get('filter_ms_mean', 0) for s in stats]):.2f} ms/frame; "
                 f"keyframes kept {counts['keyframe']} "
                 f"(keep rate {np.mean([s.get('keep_rate', 0) for s in stats if s.get('frames_total')] or [0]) * 100:.1f}%)")
        L.append(f"- Audio frames dropped (backpressure): {sum(s.get('audio_dropped', 0) for s in stats)}; "
                 f"protocol errors: {max(s.get('protocol_errors', 0) for s in stats)}")
        L.append(f"- Turns skipped (empty/hallucinated transcript): {counts['turn_skipped']}; failed turns: {counts['turn_error']}")
    out = "\n".join(L)
    print(out)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "logs" / f"profile-{stamp}.md").write_text(out, encoding="utf-8")
    print(f"\nsaved logs/profile-{stamp}.md")


if __name__ == "__main__":
    main()
