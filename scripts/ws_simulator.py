"""Transport robustness test: pretends to be one or more browsers.

Streams a WAV file in real time (32 ms PCM16 frames) plus a synthetic webcam
stream (scripts/synth_video.py: objects held up, labels changing, noise...)
over the real WebSocket, obeys the server's adaptive video_rate requests,
then reports what the server saw.

    python scripts/ws_simulator.py                                  # one client, tests/data/clean_01.wav
    python scripts/ws_simulator.py --sessions 5                     # 5 clients at once
    python scripts/ws_simulator.py --chaos                          # also send malformed messages
    python scripts/ws_simulator.py --reconnects 5                   # abrupt disconnect/reconnect cycles
    python scripts/ws_simulator.py --url ws://localhost:8000/ws --wav my.wav

Server must be running first (see README).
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
from synth_video import generate  # noqa: E402
HDR = struct.Struct("<Bd")
FRAME = 512
FRAME_S = FRAME / 16000


def labels_for(wav: Path) -> list[tuple[float, float]]:
    p = wav.with_suffix(".csv")
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            a, b = line.split(",")
            out.append((float(a), float(b)))
        except ValueError:
            pass
    return out


async def client(idx: int, url: str, audio: np.ndarray, fps: float, chaos: bool, speed: float,
                 video: list) -> dict:
    events, rtts, stats, contexts, rates, ttfabs = [], [], [], [], [], []
    audio_in = dict(frames=0, seconds=0.0)
    sent = dict(audio=0, video=0, bad=0)
    cur_fps = [fps]
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "hello", "userAgent": f"simulator-{idx}"}))

        async def reader():
            async for msg in ws:
                if isinstance(msg, bytes):
                    if msg[0] == 3:                                   # TTS audio from the agent
                        sr = struct.unpack_from("<I", msg, 13)[0]
                        audio_in["frames"] += 1
                        audio_in["seconds"] += (len(msg) - 17) / 2 / sr
                    continue
                m = json.loads(msg)
                if m["type"] == "pong":
                    rtts.append((time.perf_counter() * 1000) - m["t"])
                elif m["type"] == "stats":
                    stats.append(m)
                elif m["type"] == "visual_context":
                    contexts.append(m)
                elif m["type"] == "ttfab":
                    ttfabs.append(m)
                elif m["type"] == "video_rate":
                    cur_fps[0] = m["fps"]
                    rates.append(m["fps"])
                elif m["type"] in ("speech_start", "speech_end", "error"):
                    m["recv_wall"] = time.perf_counter()
                    events.append(m)

        rd = asyncio.create_task(reader())
        t0 = time.perf_counter()
        n_frames = len(audio) // FRAME
        next_video = 0.0
        for i in range(n_frames):
            stream_t = i * FRAME_S
            chunk = audio[i * FRAME:(i + 1) * FRAME].tobytes()
            await ws.send(HDR.pack(1, time.time() * 1000) + chunk)
            sent["audio"] += 1
            if stream_t >= next_video:
                vi = min(int(stream_t * 5), len(video) - 1)      # synthetic video is rendered at 5 fps
                await ws.send(HDR.pack(2, time.time() * 1000) + video[vi][1])
                sent["video"] += 1
                next_video += 1 / cur_fps[0]
            if i % 60 == 0:
                await ws.send(json.dumps({"type": "ping", "t": time.perf_counter() * 1000}))
            if chaos and random.random() < 0.02:
                bad = random.choice([b"", b"\x07" + b"\x00" * 20, HDR.pack(1, 0) + b"\x01",
                                     HDR.pack(2, 0) + b"not a jpeg", "{not json"])
                await ws.send(bad)
                sent["bad"] += 1
            if speed > 0:   # pace like a real microphone
                delay = t0 + (i + 1) * FRAME_S / speed - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
        await asyncio.sleep(1.5)     # let trailing events + stats arrive
        rd.cancel()
    return dict(idx=idx, events=events, rtts=rtts, stats=stats, sent=sent, contexts=contexts,
                rates=rates, ttfabs=ttfabs, audio_in=audio_in, duration=time.perf_counter() - t0)


async def reconnect_test(url: str, audio: np.ndarray, cycles: int) -> None:
    ok = 0
    for c in range(cycles):
        try:
            ws = await websockets.connect(url)
            for i in range(random.randint(10, 60)):
                await ws.send(HDR.pack(1, 0) + audio[i * FRAME:(i + 1) * FRAME].tobytes())
            ws.transport.abort()          # rip the connection out, no close handshake
            ok += 1
        except Exception as e:
            print(f"cycle {c}: {e!r}")
        await asyncio.sleep(0.2)
    print(f"reconnect test: {ok}/{cycles} abrupt disconnect/reconnect cycles OK")


def report(r: dict, labels: list[tuple[float, float]]) -> None:
    starts = [e for e in r["events"] if e["type"] == "speech_start"]
    ends = [e for e in r["events"] if e["type"] == "speech_end"]
    errors = [e for e in r["events"] if e["type"] == "error"]
    drops = sum(s["audio_dropped"] for s in r["stats"])
    print(f"\n--- client {r['idx']}: sent {r['sent']['audio']} audio / {r['sent']['video']} video / "
          f"{r['sent']['bad']} malformed msgs in {r['duration']:.1f}s")
    print(f"    speech_start={len(starts)} speech_end={len(ends)} (labelled utterances: {len(labels) or 'n/a'})")
    if r["rtts"]:
        print(f"    RTT median {st.median(r['rtts']):.1f} ms, max {max(r['rtts']):.1f} ms")
    if r["stats"]:
        afps = [s["audio_fps"] for s in r["stats"] if s["audio_fps"] > 0]
        print(f"    server audio fps (expect 31.2): median {st.median(afps) if afps else 0}; "
              f"audio dropped={drops}; VAD max {max(s['vad_ms_max'] for s in r['stats']):.2f} ms/frame")
    if errors:
        print(f"    server reported {len(errors)} protocol errors (expected with --chaos) and kept running")
    if r["stats"]:
        s = r["stats"][-1]
        print(f"    video: {s['kept_total']}/{s['frames_total']} frames kept as keyframes "
              f"({100 * s['keep_rate']:.1f}%), filter max {max(x['filter_ms_max'] for x in r['stats'])} ms; "
              f"adaptive fps changes: {r['rates'] or 'none'}")
    if r["ttfabs"]:
        tt = [x["ttfab_ms"] for x in r["ttfabs"]]
        print(f"    agent: {len(tt)} spoken replies, {r['audio_in']['seconds']:.1f}s audio received; "
              f"TTFAB median {st.median(tt):.0f} ms (max {max(tt):.0f}) "
              f"[{r['ttfabs'][0].get('stt_ms')} stt / {r['ttfabs'][0].get('llm_ttft_ms')} vlm / "
              f"{r['ttfabs'][0].get('tts_first_ms')} tts, first turn]")
    for e, c in zip(ends[:20], r["contexts"] + [None] * 20):
        vis = (f" | {len(c['ids'])} img, {c['tokens']} tok (naive {c['naive_tokens']}), select {c['select_ms']} ms"
               if c else "")
        print(f"    turn: {e['audio_ms'] - e['duration_ms']:>6} -> {e['audio_ms']:>6} ms  "
              f"(end +{e['detect_delay_ms']} ms){vis}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument("--wav", type=Path, default=ROOT / "tests" / "data" / "clean_01.wav")
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = real time, 0 = as fast as possible")
    ap.add_argument("--chaos", action="store_true")
    ap.add_argument("--reconnects", type=int, default=0)
    a = ap.parse_args()

    audio, sr = sf.read(a.wav, dtype="int16")
    if sr != 16000:
        sys.exit("WAV must be 16 kHz mono")
    if a.reconnects:
        await reconnect_test(a.url, audio, a.reconnects)
        return
    video, _ = generate(seconds=len(audio) / 16000 + 2, fps=5, seed=7)
    results = await asyncio.gather(*(client(i, a.url, audio, a.fps, a.chaos, a.speed, video)
                                     for i in range(a.sessions)))
    labels = labels_for(a.wav)
    for r in results:
        report(r, labels)


if __name__ == "__main__":
    asyncio.run(main())
