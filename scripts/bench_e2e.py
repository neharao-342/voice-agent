"""End-to-end benchmark: TTFAB over many runs + visual-verbal accuracy.

Each run opens a fresh WebSocket session (like a new browser tab) and, in real time:
  1. streams a synthetic webcam scene with KNOWN content (e.g. a red cup, a box labelled MILK)
  2. streams a spoken question (tests/data/questions/*.wav) as microphone audio
  3. keeps streaming silence + video until the agent's spoken answer has arrived
Some scenarios change the scene WHILE the question is asked, to test the Phase 2 buffering
("what am I holding now?", "what did I show you first, and what now?").

Reported per run and aggregated (p50 / p90 / p95 / max):
  ttfab_ms                 server: end-of-turn detected (speech_end) -> first audio frame written to socket
  client_ttfab_ms          client: speech_end received -> first audio frame received
  client_from_voice_end_ms client: last voiced audio sample sent -> first audio received
                           (= what a user perceives, includes the VAD's 320 ms silence wait)
  stage breakdown          STT, keyframe selection, VLM time-to-first-token, first TTS chunk
  accuracy                 does the spoken answer contain the right colour / label / object?

    python scripts/bench_e2e.py                 # all 8 scenarios x 3 repeats = 24 runs
    python scripts/bench_e2e.py --repeats 5
    python scripts/bench_e2e.py --only red_cup milk_box
Results: logs/bench-<time>.json and logs/bench-<time>.md (paste the .md into your report).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics as st
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from synth_video import Obj, Scene, render, to_jpeg  # noqa: E402

HDR = struct.Struct("<Bd")
FRAME = 512
SR = 16000
PRE_S = 2.5          # camera + silence before the question
POST_S = 9.0         # max wait for the answer after the question
QDIR = ROOT / "tests" / "data" / "questions"
BG = (150, 160, 170)

# expect: list of groups; every group must match (any alternative in the group counts)
SCENARIOS = [
    dict(name="red_cup", q="q_cup_colour", before=Scene(BG, objs=[Obj("cup", "red", 1)]),
         expect=[["red"]]),
    dict(name="milk_box", q="q_box_label", before=Scene(BG, objs=[Obj("box", "white", 2, "MILK")]),
         expect=[["milk"]]),
    dict(name="oil_bottle", q="q_bottle_text", before=Scene(BG, objs=[Obj("bottle", "yellow", 1, "OIL")]),
         expect=[["oil"]]),
    dict(name="blue_ball", q="q_ball_colour", before=Scene(BG, objs=[Obj("ball", "blue", 2)]),
         expect=[["blue"]]),
    dict(name="count_three", q="q_count",
         before=Scene(BG, objs=[Obj("cup", "green", 0), Obj("ball", "orange", 2), Obj("box", "red", 3)]),
         expect=[["three", "3"]]),
    dict(name="lights_off", q="q_light", before=Scene(BG, light=0.35, objs=[Obj("box", "white", 1, "TEA")]),
         expect=[["dark", "dim", "low light", "poorly lit"]]),
    # the object is swapped WHILE the user asks -> needs the newest (flushed) keyframe
    dict(name="swap_now", q="q_holding_now", before=Scene(BG, objs=[Obj("cup", "white", 1)]),
         after=Scene(BG, objs=[Obj("ball", "orange", 1)]), change_at=0.3,
         expect=[["orange"], ["ball", "sphere", "round"]]),
    # two different things shown during one question -> needs 2 keyframes from the turn
    dict(name="first_then_now", q="q_first_then_now",
         before=Scene(BG, objs=[Obj("box", "green", 1, "TEA")]),
         after=Scene(BG, objs=[Obj("cup", "purple", 2)]), change_at=0.45,
         expect=[["tea", "green"], ["purple"]]),
]


def pct(xs: list[float], p: float) -> float:
    return float(np.percentile(xs, p)) if xs else float("nan")


def build_video(sc: dict, q_dur: float, seed: int) -> list[tuple[float, bytes]]:
    rng = np.random.default_rng(seed)
    total = PRE_S + q_dur + POST_S
    change_t = PRE_S + sc.get("change_at", 0) * q_dur if "after" in sc else None
    frames, t = [], 0.0
    while t < total:
        if change_t is not None and change_t <= t < change_t + 0.6:      # hand moving: blurred transition
            k = (t - change_t) / 0.6
            o_in = sc["after"].objs[0]
            base = replace(sc["after"], objs=sc["after"].objs[1:])
            im = render(base, t, rng, moving=[(o_in, 0, (1 - k) * 260)], blur=2.0)
        else:
            scene = sc["after"] if change_t is not None and t >= change_t else sc["before"]
            im = render(scene, t, rng)
        frames.append((t, to_jpeg(im)))
        t += 0.2
    return frames


async def run_one(url: str, sc: dict, q_audio: np.ndarray, video: list, idx: int) -> dict:
    silence_pre = np.zeros(int(PRE_S * SR), np.int16)
    silence_post = np.zeros(int(POST_S * SR), np.int16)
    audio = np.concatenate([silence_pre, q_audio, silence_post])
    voice_end_sample = len(silence_pre) + len(q_audio)
    r = dict(scenario=sc["name"], run=idx, texts=[], transcript=None, events=[], error=None)
    t = {}
    fps = [5.0]
    done = asyncio.Event()

    async with websockets.connect(url, max_size=None) as ws:
        async def reader():
            async for msg in ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    if msg[0] == 3 and "first_audio" not in t:
                        t["first_audio"] = now
                    continue
                m = json.loads(msg)
                typ = m["type"]
                if typ in ("speech_start", "speech_pause", "speech_resume", "speech_end", "turn_start",
                           "turn_cancelled", "turn_skipped", "error"):
                    r["events"].append(typ)
                if typ == "session":
                    r["provider"] = m.get("llm")
                    r["tts"] = m.get("tts")
                elif typ == "speech_end":
                    t.setdefault("speech_end", now)
                elif typ == "video_rate":
                    fps[0] = m["fps"]
                elif typ == "transcript":
                    r["transcript"] = m["text"]
                elif typ == "assistant_text":
                    r["texts"].append(m["text"])
                elif typ == "ttfab":
                    r["server"] = m
                elif typ == "turn_metrics":
                    r["metrics"] = {k: m.get(k) for k in ("prompt_tokens", "completion_tokens", "image_tokens_est",
                                                          "llm_total_ms", "tts_chunks_ms", "first_chunk_text")}
                elif typ == "audio_end":
                    t["audio_end"] = now
                    done.set()
                elif typ == "error":
                    r["error"] = m.get("reason")

        rd = asyncio.create_task(reader())
        await ws.send(json.dumps({"type": "hello", "userAgent": "bench_e2e"}))
        t0 = time.perf_counter()
        next_video = 0.0
        n = len(audio) // FRAME
        for i in range(n):
            stream_t = i * FRAME / SR
            await ws.send(HDR.pack(1, time.time() * 1000) + audio[i * FRAME:(i + 1) * FRAME].tobytes())
            if (i + 1) * FRAME >= voice_end_sample and "voice_end" not in t:
                t["voice_end"] = time.perf_counter()
            if stream_t >= next_video:
                vi = min(int(stream_t / 0.2), len(video) - 1)
                await ws.send(HDR.pack(2, time.time() * 1000) + video[vi][1])
                next_video += 1 / fps[0]
            if done.is_set() and time.perf_counter() - t["audio_end"] > 0.5:
                break
            delay = t0 + (i + 1) * FRAME / SR - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
        rd.cancel()

    if "first_audio" in t:
        if "speech_end" in t:
            r["client_ttfab_ms"] = (t["first_audio"] - t["speech_end"]) * 1000
        r["client_from_voice_end_ms"] = (t["first_audio"] - t["voice_end"]) * 1000
    answer = " ".join(r["texts"]).lower()
    r["answer"] = answer
    r["correct"] = bool(answer) and all(any(alt in answer for alt in grp) for grp in sc["expect"])
    return r


def summarise(results: list[dict]) -> str:
    ok = [r for r in results if r.get("server")]
    lines = []
    prov = results[0].get("provider") if results else "?"
    lines.append(f"# End-to-end benchmark ({len(results)} runs, provider={prov}, tts={results[0].get('tts')})\n")

    def row(name, xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return f"| {name} | – | – | – | – | – |"
        return (f"| {name} | {pct(xs, 50):.0f} | {pct(xs, 90):.0f} | {pct(xs, 95):.0f} | {max(xs):.0f} | "
                f"{100 * sum(x < 500 for x in xs) / len(xs):.0f}% |")

    lines.append("## Latency (ms)\n")
    lines.append("| Metric | p50 | p90 | p95 | max | under 500 ms |")
    lines.append("|---|---|---|---|---|---|")
    lines.append(row("**TTFAB** (server: speech_end → first audio byte sent)", [r["server"]["ttfab_ms"] for r in ok]))
    lines.append(row("TTFAB measured by client (speech_end recv → first audio recv)",
                     [r.get("client_ttfab_ms") for r in ok]))
    lines.append(row("From voice actually ending (incl. VAD silence wait)",
                     [r.get("client_from_voice_end_ms") for r in ok]))
    lines.append("")
    lines.append("## Stage breakdown (ms, median)\n")
    lines.append("| Stage | median | p95 |")
    lines.append("|---|---|---|")
    for k, label in [("spec_lead_ms", "Speculative head start (pipeline began before speech_end)"),
                     ("stt_ms", "Speech-to-text"), ("vision_ms", "Keyframe flush + selection"),
                     ("llm_ttft_ms", "VLM time to first token"), ("first_text_chunk_ms", "VLM → first speakable chunk"),
                     ("tts_first_ms", "TTS first chunk"), ("first_audio_ready_ms", "Pipeline start → first audio ready")]:
        xs = [r["server"].get(k) for r in ok if r["server"].get(k) is not None]
        if xs:
            lines.append(f"| {label} | {st.median(xs):.0f} | {pct(xs, 95):.0f} |")
    pt = [r["metrics"]["prompt_tokens"] for r in ok if r.get("metrics") and r["metrics"].get("prompt_tokens")]
    im = [r["server"].get("images") for r in ok]
    lines.append("")
    lines.append(f"Images per turn: mean {st.mean(im):.2f}" + (f"; prompt tokens reported by API: median {st.median(pt):.0f}"
                                                               if pt else ""))
    spec = sum(1 for r in ok if r["server"].get("speculative"))
    lines.append(f"Turns started speculatively: {spec}/{len(ok)}; speculative starts cancelled because speech resumed: "
                 f"{sum(r['events'].count('speech_resume') for r in results)}")
    lines.append("")
    lines.append("## Visual-verbal accuracy\n")
    lines.append("| Scenario | correct | TTFAB p50 | example answer |")
    lines.append("|---|---|---|---|")
    for name in dict.fromkeys(r["scenario"] for r in results):
        rs = [r for r in results if r["scenario"] == name]
        c = sum(r["correct"] for r in rs)
        tt = [r["server"]["ttfab_ms"] for r in rs if r.get("server")]
        ex = next((r["answer"] for r in rs if r["answer"]), "")[:90].replace("|", "/")
        lines.append(f"| {name} | {c}/{len(rs)} | {st.median(tt):.0f} | {ex} |" if tt else f"| {name} | {c}/{len(rs)} | – | {ex} |")
    acc = sum(r["correct"] for r in results) / len(results)
    lines.append(f"\n**Overall accuracy: {sum(r['correct'] for r in results)}/{len(results)} = {100 * acc:.0f}%**")
    fails = [r for r in results if not r.get("server")]
    if fails:
        lines.append(f"\n{len(fails)} run(s) produced no audio: " +
                     "; ".join(f"{r['scenario']}#{r['run']}: {r.get('error') or ','.join(r['events'])}" for r in fails))
    if prov == "mock":
        lines.append("\n_Mock mode: answers are canned, so accuracy is meaningless. Set GROQ_API_KEY for real results._")
    return "\n".join(lines)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gap", type=float, default=1.0, help="seconds between runs (free-tier rate limits)")
    a = ap.parse_args()

    scs = [s for s in SCENARIOS if not a.only or s["name"] in a.only]
    results = []
    total = len(scs) * a.repeats
    k = 0
    for rep in range(a.repeats):
        for sc in scs:
            k += 1
            q, sr = sf.read(QDIR / f"{sc['q']}.wav", dtype="int16")
            video = build_video(sc, len(q) / SR, seed=rep * 100 + k)
            try:
                r = await run_one(a.url, sc, q, video, rep)
            except Exception as e:
                r = dict(scenario=sc["name"], run=rep, error=repr(e), events=[], answer="", correct=False, texts=[])
            results.append(r)
            s = r.get("server") or {}
            print(f"[{k:>2}/{total}] {sc['name']:<15} TTFAB {s.get('ttfab_ms', float('nan')):>6.0f} ms "
                  f"(client {r.get('client_ttfab_ms', float('nan')):>5.0f}, from voice end "
                  f"{r.get('client_from_voice_end_ms', float('nan')):>5.0f}) "
                  f"stt {s.get('stt_ms')} vlm {s.get('llm_ttft_ms')} tts {s.get('tts_first_ms')} "
                  f"{'OK ' if r['correct'] else 'BAD'} heard: {r.get('transcript')!r} -> {r['answer'][:70]!r}"
                  + (f"  ERROR {r['error']}" if r.get("error") else ""))
            await asyncio.sleep(a.gap)

    report = summarise(results)
    print("\n" + report)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / f"bench-{stamp}.json").write_text(json.dumps(results, indent=1, default=str))
    (ROOT / "logs" / f"bench-{stamp}.md").write_text(report)
    print(f"\nsaved logs/bench-{stamp}.json and logs/bench-{stamp}.md")


if __name__ == "__main__":
    asyncio.run(main())
