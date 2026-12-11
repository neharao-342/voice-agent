"""One Session per WebSocket connection.

Concurrent asyncio tasks, connected only by queues and the event bus:

    receiver ──audio_q──► vad_worker ──bus: speech_start / speech_end / vad_prob──┐
        └──────frame slot──► video_worker (FrameFilter) ──bus: keyframe──────────────┤
                                                                                       ▼
    video_rate_controller (static scene -> ask browser for fewer fps)                 │
    agent (Phase 3, agent.py): speech_pause/speech_end -> STT -> vision_for_turn() ->   │
           streaming VLM -> chunker -> TTS -> send_audio() ───────────────────┐        ▼
    sender ◄──out_q (JSON events + audio frames)◄──────────────────────────────┴─ client_forwarder
    logger (subscribes to bus)

The sender is the ONLY task that writes to the socket, so sends never interleave.
Later phases add more subscribers (turn manager, inference, TTS) without
changing anything here.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
import struct
import time
import uuid

import numpy as np
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from . import protocol
from .config import Settings
from .events import EventBus
from .metrics import RollingStat, SessionLog
from .agent import Agent
from .echo import EchoEstimator
from .vad import FRAME, SileroModel, SileroVAD, VADSegmenter
from .vision import FrameFilter, KeyframeBuffer, estimate_tokens

log = logging.getLogger("session")

CLIENT_EVENTS = {"speech_start", "speech_end", "vad_prob", "stats", "error", "session",
                 "keyframe", "visual_context",
                 "speech_pause", "speech_resume", "turn_start", "turn_cancelled", "turn_skipped",
                 "transcript", "assistant_text", "audio_start", "audio_end", "ttfab", "turn_metrics",
                 "barge_metrics", "echo_ignored"}


class Session:
    def __init__(self, ws: WebSocket, model: SileroModel, cfg: Settings, llm=None, tts=None):
        self.id = uuid.uuid4().hex[:8]
        self.ws = ws
        self.cfg = cfg
        self.bus = EventBus()
        self.log = SessionLog(cfg.log_dir, self.id)

        self.audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=cfg.audio_queue_max)
        self.frame_slot: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue(maxsize=1)  # latest frame only
        # JSON events (str) and audio frames (tuple). Unbounded: audio is never dropped; JSON events
        # are dropped only if the client falls far behind (see _enqueue_out).
        self.out_q: asyncio.Queue[str | tuple] = asyncio.Queue()
        self.prio_q: asyncio.Queue[tuple] = asyncio.Queue()   # control messages that jump the queue (barge-in)
        self._out_wakeup = asyncio.Event()

        self.vad = SileroVAD(model)
        self.seg = VADSegmenter(cfg.vad)
        self.latest_frame: tuple[float, bytes] | None = None

        # Phase 2: visual buffering
        vc = cfg.vision
        self.vfilter = FrameFilter(vc)
        self.keyframes = KeyframeBuffer(vc.buffer_size)
        self.vision_lock = asyncio.Lock()            # FrameFilter runs in a worker thread
        self.frame_times: list[float] = []           # arrival times, for the naive-baseline token count
        self.turn_start_t = 0.0
        self.fps_target = vc.fps_high
        self.vfilter_ms = RollingStat()
        self.kept_total = 0
        self.frames_total = 0
        self.record_dir = cfg.log_dir / "frames" / self.id if vc.record_frames else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.perf_counter()

        # Phase 3: audio output bookkeeping + the agent
        self.cancelled_audio: set[int] = set()       # turn ids whose queued audio must not be sent
        self.audio_started: set[int] = set()
        self.on_first_audio = None                   # set by Agent
        self.llm, self.tts = llm, tts
        # Phase 4: barge-in state
        bc = cfg.barge
        self._barge_frames = max(1, bc.min_ms // 32)
        self._barge_run = 0
        self._barge_onset_ms = 0
        self.echo = EchoEstimator(max_lag_frames=max(1, bc.echo_window_ms // 32), prior=bc.echo_coupling_prior)
        self._echo_turn = None
        self._suspect = False          # current utterance started while the agent was talking (maybe echo)
        self._audio_ms = 0             # stream clock: ms of mic audio processed
        # subscribe before anything is published (so the first "session" event isn't lost)
        self._client_q = self.bus.subscribe(CLIENT_EVENTS)
        self._log_q = self.bus.subscribe(None)
        self.agent = Agent(self, llm, tts, cfg) if llm is not None and tts is not None else None

        # counters (reset every stats interval unless noted)
        self.c = dict(audio_frames=0, audio_bytes=0, video_frames=0, video_bytes=0,
                      audio_dropped=0, video_dropped=0, out_dropped=0, video_kept=0)
        self.protocol_errors = 0           # total, not reset
        self.vad_ms = RollingStat()

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        self.log.write("session_open", session=self.id)
        self.bus.publish("session", id=self.id, vad=self.cfg.vad.__dict__,
                         llm=getattr(self.llm, "name", None), tts=getattr(self.tts, "name", None),
                         tts_sample_rate=getattr(self.tts, "sample_rate", None),
                         llm_rtt_ms=getattr(self.llm, "last_rtt_ms", None),
                         vision={k: v for k, v in self.cfg.vision.__dict__.items() if k != "record_frames"})
        tasks = [
            asyncio.create_task(self._receiver(), name="receiver"),
            asyncio.create_task(self._vad_worker(), name="vad"),
            asyncio.create_task(self._video_worker(), name="video"),
            asyncio.create_task(self._turn_tracker(), name="turn_tracker"),
            asyncio.create_task(self._video_rate_controller(), name="video_rate"),
            asyncio.create_task(self._client_forwarder(), name="forwarder"),
            asyncio.create_task(self._sender(), name="sender"),
            asyncio.create_task(self._logger(), name="logger"),
            asyncio.create_task(self._stats(), name="stats"),
        ]
        if self.agent:
            tasks.append(asyncio.create_task(self.agent.run(), name="agent"))
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is not None:
                    log.error("[%s] task %s crashed: %r", self.id, t.get_name(), t.exception())
                    self.log.write("task_crash", task=t.get_name(), error=repr(t.exception()))
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.log.write("session_close", protocol_errors=self.protocol_errors)
            self.log.close()
            if self.ws.client_state == WebSocketState.CONNECTED:
                try:
                    await self.ws.close()
                except Exception:
                    pass
            log.info("[%s] session closed", self.id)

    # ------------------------------------------------------------------ ingest
    async def _receiver(self) -> None:
        while True:
            try:
                msg = await self.ws.receive()
            except WebSocketDisconnect:
                return
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                self._on_binary(msg["bytes"])
            elif msg.get("text") is not None:
                self._on_text(msg["text"])

    def _on_binary(self, data: bytes) -> None:
        try:
            kind, ts, payload = protocol.unpack(data)
        except protocol.ProtocolError as e:
            self._protocol_error(str(e))
            return

        if kind == protocol.MSG_AUDIO_IN:
            if len(payload) % 2:
                self._protocol_error("odd-length PCM16 payload")
                return
            self.c["audio_frames"] += 1
            self.c["audio_bytes"] += len(payload)
            if self.audio_q.full():                  # backpressure: drop oldest, never block the socket
                self.audio_q.get_nowait()
                self.c["audio_dropped"] += 1
            self.audio_q.put_nowait(payload)

        elif kind == protocol.MSG_VIDEO_IN:
            if not payload.startswith(b"\xff\xd8"):
                self._protocol_error("video payload is not a JPEG")
                return
            self.c["video_frames"] += 1
            self.c["video_bytes"] += len(payload)
            if self.frame_slot.full():                # only the newest frame matters
                self.frame_slot.get_nowait()
                self.c["video_dropped"] += 1
            self.frame_slot.put_nowait((ts, payload))

    def _on_text(self, text: str) -> None:
        try:
            m = json.loads(text)
        except json.JSONDecodeError:
            self._protocol_error("invalid JSON")
            return
        t = m.get("type")
        if t == "ping":   # answer immediately so the client can measure round-trip time
            self._enqueue_out(json.dumps({"type": "pong", "t": m.get("t"), "server_ms": time.time() * 1000}))
        elif t == "hello":
            self.log.write("client_hello", **{k: v for k, v in m.items() if k != "type"})
        elif t == "client_metric":           # client-side measurements (e.g. TTFAB as heard by the browser)
            self.log.write("client_metric", **{k: v for k, v in m.items() if k != "type"})
        elif t == "reset_vad":
            self.vad.reset()
            self.seg.reset()

    def _protocol_error(self, reason: str) -> None:
        self.protocol_errors += 1
        if self.protocol_errors <= 20:   # don't flood the client or the log
            self.bus.publish("error", reason=reason)

    # ------------------------------------------------------------------ VAD
    async def _vad_worker(self) -> None:
        buf = bytearray()
        frame_bytes = FRAME * 2
        n = 0
        while True:
            buf += await self.audio_q.get()
            while len(buf) >= frame_bytes:          # re-chunk: works whatever size the client sends
                frame = bytes(buf[:frame_bytes])
                del buf[:frame_bytes]
                x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0

                t0 = time.perf_counter()
                p = self.vad.prob(x)
                self.vad_ms.add((time.perf_counter() - t0) * 1000)
                self._audio_ms += 32
                if self.agent and self.cfg.barge.enabled:
                    self._barge_check(x, p)

                for ev in self.seg.process(frame, p):
                    if ev.kind == "speech_start":
                        # speech that starts while the agent talks may just be its own echo: it only
                        # becomes a real turn once the barge-in check (or post-playback speech) confirms it
                        self._suspect = bool(self.agent and self.cfg.barge.enabled and self.agent.agent_speaking())
                        self.bus.publish("speech_start", audio_ms=ev.audio_ms,
                                         detect_delay_ms=ev.detection_delay_ms, during_agent=self._suspect)
                    elif self._suspect and ev.kind in ("speech_pause", "speech_resume", "speech_end"):
                        if ev.kind == "speech_end":
                            self.bus.publish("echo_ignored", duration_ms=ev.duration_ms)
                            self._suspect = False
                        continue
                    elif ev.kind == "speech_pause":
                        self.bus.publish("speech_pause", audio_ms=ev.audio_ms,
                                         detect_delay_ms=ev.detection_delay_ms, duration_ms=ev.duration_ms,
                                         audio=ev.audio)
                    elif ev.kind == "speech_resume":
                        self.bus.publish("speech_resume", audio_ms=ev.audio_ms)
                    else:
                        self.bus.publish("speech_end", audio_ms=ev.audio_ms,
                                         detect_delay_ms=ev.detection_delay_ms,
                                         duration_ms=ev.duration_ms, forced=ev.forced,
                                         audio=ev.audio)   # PCM16 utterance for STT (Phase 3)
                n += 1
                if n % self.cfg.vad_prob_every_n_frames == 0:
                    self.bus.publish("vad_prob", p=round(p, 3), speaking=self.seg.in_speech)
            await asyncio.sleep(0)                  # let other tasks run between bursts

    def _barge_check(self, x: np.ndarray, p: float) -> None:
        """Phase 4: runs on every 32 ms mic frame. Fires a barge-in when, during agent speech,
        the user produces BARGE_MIN_MS of confident speech that is louder than the echo floor."""
        bc = self.cfg.barge
        speaking = self.agent.agent_speaking()
        rms = float(np.sqrt(np.mean(x * x)) + 1e-9)
        if not speaking:
            # agent finished while a "suspect" utterance is going on: real speech now, accept it
            if self._suspect and p >= bc.threshold:
                self._barge_run += 1
                if self._barge_run >= self._barge_frames:
                    self._suspect = False
            else:
                self._barge_run = 0
            return
        pred = 0.0
        if bc.echo_guard:
            ref = self.agent.echo_reference(time.perf_counter())
            if ref is not None:
                turn_id, k, env = ref
                if turn_id != self._echo_turn:
                    self.echo.reset_turn()
                    self._echo_turn = turn_id
                # predicted echo level for this frame; learn only from frames that aren't a barge candidate
                pred = self.echo.predict(rms, k, env, learn=self._barge_run == 0)
            loud = rms >= max(bc.min_rms, bc.echo_gain * pred)
        else:
            loud = rms >= bc.min_rms
        if p >= bc.threshold and loud:
            if self._barge_run == 0:
                self._barge_onset_ms = self._audio_ms - 32
            self._barge_run += 1
        else:
            self._barge_run = 0
        if self._barge_run == self._barge_frames:
            self._suspect = False                        # it's the user, not echo
            self.agent.on_barge_in(onset_audio_ms=self._barge_onset_ms,
                                   detect_ms=self._audio_ms - self._barge_onset_ms,
                                   rms=round(rms, 4), echo_floor=round(pred, 4),
                                   echo_coupling=round(self.echo.coupling, 3), echo_lag_ms=self.echo.lag * 32)

    # ------------------------------------------------------------------ video (Phase 2)
    async def _video_worker(self) -> None:
        """Every frame goes through the cheap FrameFilter; only frames with new visual
        information become keyframes (resized + base64-encoded once, here, off the critical path)."""
        while True:
            ts, jpeg = await self.frame_slot.get()
            now = time.perf_counter()
            self.latest_frame = (ts, jpeg)
            self.frames_total += 1
            self.frame_times.append(now)
            if len(self.frame_times) > 600:
                del self.frame_times[:300]
            if self.record_dir:
                (self.record_dir / f"{self.frames_total:06d}_{int((now - self.t0) * 1000)}.jpg").write_bytes(jpeg)
            t0 = time.perf_counter()
            async with self.vision_lock:
                kf = await asyncio.to_thread(self.vfilter.process, now, jpeg)
            self.vfilter_ms.add((time.perf_counter() - t0) * 1000)
            if kf:
                self._on_keyframe(kf)

    def _on_keyframe(self, kf) -> None:
        self.keyframes.add(kf)
        self.c["video_kept"] += 1
        self.kept_total += 1
        self.bus.publish("keyframe", id=kf.id, reason=kf.reason, width=kf.width, height=kf.height,
                         tokens=kf.tokens, bytes=len(kf.jpeg), thumb=kf.thumb_b64)

    async def _turn_tracker(self) -> None:
        q = self.bus.subscribe({"speech_start"})
        while True:
            ev = await q.get()
            # when speech really began (the event fires min_speech_ms later)
            self.turn_start_t = ev.t - ev.data.get("detect_delay_ms", 0) / 1000
            await self._set_fps(self.cfg.vision.fps_high)      # user may be about to show something

    async def vision_for_turn(self, t_end: float) -> list:
        """Called by the agent when a turn's reply starts: finish any in-progress visual change,
        then choose <= VISION_MAX_IMAGES diverse keyframes (already encoded) for the VLM."""
        vc = self.cfg.vision
        t0 = time.perf_counter()
        async with self.vision_lock:
            kf = await asyncio.to_thread(self.vfilter.flush)   # change in progress? keep it now
        if kf:
            self._on_keyframe(kf)
        sel = self.keyframes.select_for_turn(self.turn_start_t, t_end, vc.max_images_per_turn,
                                             vc.lookback_s, vc.change_threshold)
        select_ms = (time.perf_counter() - t0) * 1000
        n_frames = sum(1 for t in self.frame_times if self.turn_start_t <= t <= t_end)
        naive = n_frames * estimate_tokens(640, 480, vc.patch_px, vc.tokens_per_image)
        self.bus.publish(
            "visual_context", ids=[k.id for k in sel], reasons=[k.reason for k in sel],
            ages_ms=[round((t_end - k.t) * 1000) for k in sel], tokens=sum(k.tokens for k in sel),
            naive_tokens=naive, frames_in_turn=n_frames, select_ms=round(select_ms, 2))
        return sel

    async def _video_rate_controller(self) -> None:
        """Dynamic downsampling at the source: when nothing has moved for a while (and the user
        isn't talking), ask the browser to send fewer frames; go back up on any change."""
        vc = self.cfg.vision
        while True:
            await asyncio.sleep(0.25)
            static = (time.perf_counter() - self.vfilter.last_change_t) > vc.static_after_s
            want = vc.fps_low if static and not self.seg.in_speech else vc.fps_high
            await self._set_fps(want)

    async def _set_fps(self, fps: float) -> None:
        if fps != self.fps_target:
            self.fps_target = fps
            self._enqueue_out(json.dumps({"type": "video_rate", "fps": fps}))
            self.log.write("video_rate", fps=fps)

    # ------------------------------------------------------------------ output
    async def _client_forwarder(self) -> None:
        q = self._client_q
        while True:
            ev = await q.get()
            data = {k: v for k, v in ev.data.items()
                    if not k.startswith("_") and not isinstance(v, (bytes, bytearray))}
            self._enqueue_out(json.dumps({"type": ev.name, **data}))

    def _enqueue_out(self, item: str) -> None:
        if self.out_q.qsize() > self.cfg.out_queue_max:     # client far behind: shed JSON, never audio
            self.c["out_dropped"] += 1
            return
        self.out_q.put_nowait(item)
        self._out_wakeup.set()

    def send_priority(self, text: str, on_sent=None) -> None:
        """Control message that overtakes everything queued (used for barge-in stop)."""
        self.prio_q.put_nowait(("prio", text, on_sent))
        self._out_wakeup.set()

    def send_audio(self, turn_id: int, pcm: bytes, sample_rate: int, chunk_ms: int) -> None:
        """Queue TTS audio as ~chunk_ms frames. Payload: uint32 turn_id, uint32 sample_rate, PCM16."""
        step = max(2, int(sample_rate * chunk_ms / 1000) * 2)
        head = struct.pack("<II", turn_id, sample_rate)
        for i in range(0, len(pcm), step):
            self.out_q.put_nowait(("audio", turn_id, protocol.pack(protocol.MSG_AUDIO_OUT, time.time() * 1000,
                                                                     head + pcm[i:i + step])))
        self._out_wakeup.set()

    def cancel_audio(self, turn_id: int) -> int:
        """Drop this turn's audio that is still queued; the sender also skips any that slips in later."""
        self.cancelled_audio.add(turn_id)
        kept, dropped = [], 0
        while not self.out_q.empty():
            it = self.out_q.get_nowait()
            if isinstance(it, tuple) and it[1] == turn_id:
                dropped += 1
            else:
                kept.append(it)
        for it in kept:
            self.out_q.put_nowait(it)
        return dropped

    async def _sender(self) -> None:
        while True:
            if not self.prio_q.empty():
                item = self.prio_q.get_nowait()
            elif not self.out_q.empty():
                item = self.out_q.get_nowait()
            else:
                self._out_wakeup.clear()
                await self._out_wakeup.wait()
                continue
            try:
                if isinstance(item, tuple) and item[0] == "prio":
                    _, text, on_sent = item
                    await self.ws.send_text(text)
                    if on_sent:
                        on_sent(time.perf_counter())
                elif isinstance(item, tuple):
                    _, turn_id, frame = item
                    if turn_id in self.cancelled_audio:
                        continue
                    await self.ws.send_bytes(frame)
                    if turn_id not in self.audio_started:
                        self.audio_started.add(turn_id)
                        if self.on_first_audio:
                            self.on_first_audio(turn_id, time.perf_counter())
                else:
                    await self.ws.send_text(item)
            except (WebSocketDisconnect, RuntimeError):
                return

    # ------------------------------------------------------------------ observability
    async def _logger(self) -> None:
        q = self._log_q
        while True:
            ev = await q.get()
            if ev.name == "vad_prob":                # too frequent; summarised in stats instead
                continue
            self.log.write(ev.name, **{k: v for k, v in ev.data.items() if k != "thumb"})

    async def _stats(self) -> None:
        interval = self.cfg.stats_interval_s
        while True:
            await asyncio.sleep(interval)
            c = self.c
            self.bus.publish(
                "stats",
                audio_fps=round(c["audio_frames"] / interval, 1),
                audio_kbps=round(c["audio_bytes"] * 8 / 1000 / interval, 1),
                video_fps=round(c["video_frames"] / interval, 1),
                video_kbps=round(c["video_bytes"] * 8 / 1000 / interval, 1),
                audio_dropped=c["audio_dropped"], video_dropped=c["video_dropped"],
                out_dropped=c["out_dropped"], audio_q=self.audio_q.qsize(),
                vad_ms_mean=round(self.vad_ms.mean, 3), vad_ms_max=round(self.vad_ms.max, 3),
                protocol_errors=self.protocol_errors, in_speech=self.seg.in_speech,
                video_kept=c["video_kept"], frames_total=self.frames_total, kept_total=self.kept_total,
                keep_rate=round(self.kept_total / self.frames_total, 4) if self.frames_total else 0,
                filter_ms_mean=round(self.vfilter_ms.mean, 2), filter_ms_max=round(self.vfilter_ms.max, 2),
                fps_target=self.fps_target,
                **({f"agent_{k}": v for k, v in self.agent.counters.items()} if self.agent else {}),
            )
            for k in c:
                c[k] = 0
            self.vad_ms.reset()
            self.vfilter_ms.reset()
