"""Phase 4 benchmark: barge-in (interruption) speed and robustness to speaker echo.

Simulates a user WITH LOUDSPEAKERS: everything the agent says is mixed back into the
"microphone" (delayed 50 ms, at --echo gain) exactly like a laptop without perfect echo
cancellation. Two kinds of runs:

  interrupt  ask a question; while the answer is playing, interrupt with a new spoken
             question ("What colour is the ball?"). Measures:
               detect_ms              speech onset -> barge-in confirmed (server VAD)
               decision_to_sent_ms    confirmed -> stop message written to the socket (server)
               decision_to_recv_ms    confirmed -> stop message received by the client
               onset_to_stop_ms       user starts talking -> client playback stopped (end to end)
               stale_frames           audio frames of the old answer received after the stop (should be 0)
               generation_cancelled   confirmed -> VLM/TTS tasks fully cancelled
             and checks the interruption is answered afterwards (conversation continues).
  echo_only  ask a question and let the answer play out with echo and NO interruption.
             Any barge-in here is a false positive (the agent interrupting itself).

    python scripts/bench_bargein.py                       # 10 interrupt + 5 echo-only runs, echo gain 0.3
    python scripts/bench_bargein.py --echo 0              # headphones (no echo)
    python scripts/bench_bargein.py --runs 20 --echo-runs 10
Results: logs/bargein-<time>.json / .md
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as st
import struct
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from synth_video import Obj, Scene, render, to_jpeg  # noqa: E402

HDR = struct.Struct("<Bd")
FRAME, SR = 512, 16000
QDIR = ROOT / "tests" / "data" / "questions"
ECHO_DELAY_S = 0.05


def pct(xs, p):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, p)) if xs else float("nan")


class Speaker:
    """Simulated loudspeaker: plays received TTS audio on a timeline (16 kHz) so it can be echoed."""

    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.t0 = None              # wall time of sample 0
        self.stopped_at = None

    def add(self, pcm: bytes, sr: int):
        x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        n = int(len(x) * SR / sr)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        now = time.time()
        if self.t0 is None or self.stopped_at is not None:
            self.t0, self.buf, self.stopped_at = now + 0.02, np.zeros(0, np.float32), None
        start = max(int((now + 0.02 - self.t0) * SR), len(self.buf))
        if start > len(self.buf):
            self.buf = np.concatenate([self.buf, np.zeros(start - len(self.buf), np.float32)])
        self.buf = np.concatenate([self.buf, x])

    def stop(self):
        self.stopped_at = time.time()

    def echo(self, t_wall: float, n: int) -> np.ndarray:
        if self.t0 is None:
            return np.zeros(n, np.float32)
        i = int((t_wall - ECHO_DELAY_S - self.t0) * SR)
        end_limit = len(self.buf)
        if self.stopped_at is not None:
            end_limit = min(end_limit, int((self.stopped_at - self.t0) * SR))
        out = np.zeros(n, np.float32)
        for k in range(n):
            j = i + k
            if 0 <= j < end_limit:
                out[k] = self.buf[j]
        return out

    def playing(self, t_wall: float) -> bool:
        if self.t0 is None or self.stopped_at is not None:
            return False
        return self.t0 <= t_wall < self.t0 + len(self.buf) / SR


async def run_one(url: str, kind: str, echo_gain: float, seed: int) -> dict:
    rnd = random.Random(seed)
    q1, _ = sf.read(QDIR / "q_cup_colour.wav", dtype="float32")
    q2, _ = sf.read(QDIR / "q_ball_colour.wav", dtype="float32")
    scene = Scene((150, 160, 170), objs=[Obj("cup", "red", 0), Obj("ball", "blue", 3)])
    rng = np.random.default_rng(seed)
    video = [to_jpeg(render(scene, i * 0.2, rng)) for i in range(25)]

    spk = Speaker()
    r = dict(kind=kind, seed=seed, barge=[], barge_metrics=[], transcripts=[], answers={}, echo_ignored=0,
             turns=[], stale_frames=0, error=None)
    state = dict(phase="pre", cancelled=set(), first_audio=None, interrupt_at=None, onset_wall=None)
    interrupt_delay = rnd.uniform(0.4, 1.2)

    async with websockets.connect(url, max_size=None) as ws:
        async def reader():
            async for msg in ws:
                now = time.time()
                if isinstance(msg, bytes):
                    if msg[0] == 3:
                        turn_id, sr = struct.unpack_from("<II", msg, 9)
                        if turn_id in state["cancelled"]:
                            r["stale_frames"] += 1
                            continue
                        spk.add(msg[17:], sr)
                        if state["first_audio"] is None:
                            state["first_audio"] = now
                    continue
                m = json.loads(msg)
                t = m["type"]
                if t == "barge_in":
                    spk.stop()                                   # browser stops playback here
                    state["cancelled"].add(m["turn_id"])
                    m["recv_wall"] = now
                    r["barge"].append(m)
                elif t == "barge_metrics":
                    r["barge_metrics"].append(m)
                elif t == "turn_start":
                    r["turns"].append(m["turn_id"])
                elif t == "transcript":
                    r["transcripts"].append(m["text"])
                elif t == "assistant_text":
                    r["answers"].setdefault(m["turn_id"], []).append(m["text"])
                elif t == "echo_ignored":
                    r["echo_ignored"] += 1
                elif t == "error":
                    r["error"] = m.get("reason")

        rd = asyncio.create_task(reader())
        await ws.send(json.dumps({"type": "hello", "userAgent": "bench_bargein"}))
        # mic timeline: 2 s silence, question 1, then silence; the interruption is inserted live
        mic = np.concatenate([np.zeros(2 * SR, np.float32), q1]).astype(np.float32)
        t0 = time.perf_counter()
        i, vi, inserted, deadline = 0, 0, False, 30.0
        while time.perf_counter() - t0 < deadline:
            now = time.time()
            stream_t = i * FRAME / SR
            # interrupt once the answer has been playing for interrupt_delay seconds
            if kind == "interrupt" and not inserted and state["first_audio"] and \
                    now - state["first_audio"] >= interrupt_delay and spk.playing(now):
                pos = (i + 1) * FRAME
                if len(mic) < pos:
                    mic = np.concatenate([mic, np.zeros(pos - len(mic), np.float32)])
                mic = np.concatenate([mic[:pos], q2])
                inserted = True
                state["interrupt_pos"] = pos
            frame = mic[i * FRAME:(i + 1) * FRAME]
            if len(frame) < FRAME:
                frame = np.concatenate([frame, np.zeros(FRAME - len(frame), np.float32)])
            if inserted and state["onset_wall"] is None and i * FRAME >= state["interrupt_pos"]:
                state["onset_wall"] = now
            frame = frame + echo_gain * spk.echo(now, FRAME)
            pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes()
            await ws.send(HDR.pack(1, now * 1000) + pcm)
            if stream_t >= vi * 0.2:
                await ws.send(HDR.pack(2, now * 1000) + video[vi % len(video)])
                vi += 1
            # finish: echo_only -> after answer finished playing; interrupt -> after 2nd answer finished
            if state["first_audio"] and not spk.playing(now) and len(mic) <= i * FRAME:
                answered = len(r["answers"]) >= (2 if kind == "interrupt" else 1)
                if answered and now - state["first_audio"] > 1.0:
                    await asyncio.sleep(0.8)
                    break
            i += 1
            delay = t0 + i * FRAME / SR - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        await asyncio.sleep(0.3)
        rd.cancel()

    # a barge-in before the user actually interrupted (or in an echo-only run) is a FALSE one
    onset = state["onset_wall"]
    real = [b for b in r["barge"] if onset is not None and b["recv_wall"] >= onset]
    r["false_barge"] = len(r["barge"]) - len(real)
    r["detected"] = bool(real)
    if real:
        b = real[0]
        r["decision_to_recv_ms"] = b["recv_wall"] - b["decision_wall_ms"] / 1000
        r["decision_to_recv_ms"] *= 1000
        if state["onset_wall"]:
            r["onset_to_stop_ms"] = (b["recv_wall"] - state["onset_wall"]) * 1000
        r["detect_ms"] = b["detect_ms"]
        r["played_s"] = b["played_s"]
    bms = [bm for bm in r["barge_metrics"] if real and bm["turn_id"] == real[0]["turn_id"]]
    if bms:
        bm = bms[0]
        r["decision_to_sent_ms"] = bm.get("decision_to_sent_ms")
        r["generation_cancelled_ms"] = bm.get("generation_cancelled_ms")
        r["was_generating"] = bm.get("was_generating")
        r["frames_purged"] = bm.get("frames_purged")
    answers = [" ".join(v) for k, v in sorted(r["answers"].items())]
    r["answer_after"] = answers[-1] if kind == "interrupt" and len(answers) >= 2 else None
    r["interrupt_delay_s"] = round(interrupt_delay, 2)
    return r


def summarise(results: list[dict], echo_gain: float) -> str:
    ints = [r for r in results if r["kind"] == "interrupt"]
    echo = [r for r in results if r["kind"] == "echo_only"]
    L = [f"# Barge-in benchmark ({len(ints)} interrupt runs, {len(echo)} echo-only runs, "
         f"speaker echo gain {echo_gain})\n"]
    det = sum(1 for r in ints if r.get("detected"))
    L.append(f"Interruptions detected: **{det}/{len(ints)}**\n")
    L.append("| Metric (ms) | p50 | p90 | p95 | max |")
    L.append("|---|---|---|---|---|")
    for k, label in [("detect_ms", "Speech onset → barge-in confirmed (VAD, by design ≥ BARGE_MIN_MS)"),
                     ("decision_to_sent_ms", "Confirmed → stop message sent (server)"),
                     ("decision_to_recv_ms", "**Confirmed → playback stopped at client**"),
                     ("onset_to_stop_ms", "User starts speaking → playback stopped (end to end)"),
                     ("generation_cancelled_ms", "Confirmed → VLM/TTS generation fully cancelled")]:
        xs = [r.get(k) for r in ints if r.get(k) is not None]
        if xs:
            L.append(f"| {label} | {pct(xs, 50):.1f} | {pct(xs, 90):.1f} | {pct(xs, 95):.1f} | {max(xs):.1f} |")
    stop = [r.get("decision_to_recv_ms") for r in ints if r.get("decision_to_recv_ms") is not None]
    if stop:
        L.append(f"\nConfirmed → stopped under 150 ms: **{sum(x < 150 for x in stop)}/{len(stop)}**; "
                 f"end-to-end (onset → stopped) under 150 ms: "
                 f"{sum(1 for r in ints if (r.get('onset_to_stop_ms') or 1e9) < 150)}/{len(stop)}")
    L.append(f"Stale audio frames of the interrupted answer received after the stop: "
             f"**{sum(r['stale_frames'] for r in ints)}** (total over all runs)")
    L.append(f"Queued frames purged server-side: {sum(r.get('frames_purged') or 0 for r in ints)}; "
             f"runs where generation was still running and got cancelled: "
             f"{sum(1 for r in ints if r.get('was_generating'))}")
    cont = sum(1 for r in ints if r.get("answer_after"))
    L.append(f"Interruption answered afterwards (conversation continues): **{cont}/{len(ints)}**")
    ball = sum(1 for r in ints if r.get("answer_after") and "blue" in r["answer_after"].lower())
    L.append(f"…and the new answer is correct (mentions the blue ball): {ball}/{len(ints)}")
    fb = sum(r.get("false_barge", 0) for r in results)
    L.append(f"\n**False barge-ins (agent interrupted by its own echo or before the user spoke): {fb} "
             f"in {len(results)} runs** ({len(echo)} echo-only runs where nobody interrupts); "
             f"echo utterances ignored by the guard: {sum(r['echo_ignored'] for r in results)}")
    errs = [r for r in results if r.get("error")]
    if errs:
        L.append("\nErrors: " + "; ".join(f"{r['kind']}#{r['seed']}: {r['error']}" for r in errs))
    return "\n".join(L)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--echo-runs", type=int, default=5)
    ap.add_argument("--echo", type=float, default=0.3, help="speaker->mic echo gain (0 = headphones)")
    ap.add_argument("--gap", type=float, default=1.0)
    a = ap.parse_args()
    results = []
    plan = [("interrupt", s) for s in range(a.runs)] + [("echo_only", 1000 + s) for s in range(a.echo_runs)]
    for n, (kind, seed) in enumerate(plan, 1):
        try:
            r = await run_one(a.url, kind, a.echo, seed)
        except Exception as e:
            r = dict(kind=kind, seed=seed, barge=[], error=repr(e), stale_frames=0, echo_ignored=0)
        results.append(r)
        print(f"[{n:>2}/{len(plan)}] {kind:<9} detected={r.get('detected')} false={r.get('false_barge')} "
              f"detect={r.get('detect_ms')} sent={r.get('decision_to_sent_ms')} "
              f"recv={r.get('decision_to_recv_ms', float('nan')):.1f} onset->stop={r.get('onset_to_stop_ms', float('nan')):.0f} "
              f"gen_cancel={r.get('generation_cancelled_ms')} stale={r['stale_frames']} echo_ignored={r['echo_ignored']} "
              f"after: {(r.get('answer_after') or '')[:50]!r}" + (f" ERROR {r['error']}" if r.get("error") else ""))
        await asyncio.sleep(a.gap)
    rep = summarise(results, a.echo)
    print("\n" + rep)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / f"bargein-{stamp}.json").write_text(json.dumps(results, indent=1, default=str))
    (ROOT / "logs" / f"bargein-{stamp}.md").write_text(rep)
    print(f"\nsaved logs/bargein-{stamp}.json and .md")


if __name__ == "__main__":
    asyncio.run(main())
