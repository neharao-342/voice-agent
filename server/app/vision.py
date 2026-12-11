"""Phase 2: dynamic visual buffering.

FrameFilter   decides, frame by frame, whether an incoming webcam frame carries
              NEW visual information. Most frames don't (the scene is static),
              so they are discarded after a ~1 ms check.
KeyframeBuffer keeps the last few keyframes, already resized and JPEG/base64
              encoded, so nothing expensive happens when the user stops talking.
select_for_turn picks at most N diverse keyframes relevant to the user's turn,
              which bounds the image tokens sent to the VLM.

How "new information" is measured (cheap, robust to webcam noise):
  1. Decode the JPEG straight to 160x120 greyscale (libjpeg DCT scaling: ~4x
     cheaper than a full decode), then average-pool to 40x30.
  2. Subtract each image's mean brightness (so auto-exposure / flicker is ignored).
  3. Split the absolute difference into a 8x6 grid; take the MAX cell mean.
     -> a change in a small region (a new object, a changed label) still counts,
        while sensor noise averages out inside each cell.
  4. Separately, a large overall brightness change (light on/off) also counts.
  5. Thresholds adapt: never below noise_mult x the median frame-to-frame noise.

When a change is detected we wait for the scene to SETTLE (consecutive frames
similar again) and keep that frame, so we store "the object being held up",
not a motion-blurred frame of the hand moving. If it never settles we keep
the sharpest frame seen within max_settle_ms.
"""
from __future__ import annotations

import base64
import io
import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .config import VisionConfig

SMALL_W, SMALL_H = 160, 120          # decode size for analysis
POOL = 2                             # 160x120 -> 80x60 signature (3 channels: Y, Cb, Cr)
GRID_W, GRID_H = 8, 6                # 48 cells of 10x10 signature pixels
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]   # tolerate ~8 px motion at 640x480


# ---------------------------------------------------------------------------- helpers
def decode_small(jpeg: bytes) -> np.ndarray:
    """JPEG -> 160x120 YCbCr float array (Y = brightness, Cb/Cr = colour)."""
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (SMALL_W, SMALL_H))         # DCT-domain downscale while decoding
    im = im.convert("YCbCr")
    if im.size != (SMALL_W, SMALL_H):
        im = im.resize((SMALL_W, SMALL_H), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def signature(img: np.ndarray) -> np.ndarray:
    h, w, c = img.shape
    return img.reshape(h // POOL, POOL, w // POOL, POOL, c).mean(axis=(1, 3))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian of the brightness channel: low = blurry (motion blur, out of focus)."""
    g = img[..., 0]
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Returns (local_change, brightness_change) between two signatures.

    local_change: per pixel, the smallest difference to b within +-1 signature pixel
    (so a person swaying or camera jitter doesn't count), max over Y/Cb/Cr (so a red->green
    swap with equal brightness still counts), averaged per grid cell, max over cells."""
    ma, mb = float(a[..., 0].mean()), float(b[..., 0].mean())
    a = a.copy(); b = b.copy()
    a[..., 0] -= ma
    b[..., 0] -= mb
    h, w, _ = a.shape
    bp = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
    d = None
    for dy, dx in SHIFTS:
        ds = np.abs(a - bp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]).max(axis=2)
        d = ds if d is None else np.minimum(d, ds)
    cells = d.reshape(GRID_H, h // GRID_H, GRID_W, w // GRID_W).mean(axis=(1, 3))
    return float(cells.max()), abs(ma - mb)


def estimate_tokens(w: int, h: int, patch: int, fixed: int = 0) -> int:
    """Image tokens: a fixed count per image if the model documents one (Groq qwen3.8: 2048),
    otherwise ceil(w/patch) * ceil(h/patch)."""
    if fixed > 0:
        return fixed
    return math.ceil(w / patch) * math.ceil(h / patch)


# ---------------------------------------------------------------------------- data
@dataclass
class Keyframe:
    id: int
    t: float                 # arrival time (seconds, same clock as the caller passes in)
    reason: str              # first | change | change_timeout | settled | heartbeat | flush
    jpeg: bytes              # prompt-ready JPEG (longest side <= max_side)
    b64: str                 # base64 of jpeg, ready for the VLM request
    width: int
    height: int
    tokens: int              # estimated image tokens
    sig: np.ndarray = field(repr=False)
    sharp: float = 0.0
    thumb_b64: str = ""      # small preview for the UI


@dataclass
class _Pending:
    start: float
    best_sharp: float
    best_jpeg: bytes
    best_sig: np.ndarray
    best_t: float


# ---------------------------------------------------------------------------- filter
class FrameFilter:
    def __init__(self, cfg: VisionConfig, make_thumbs: bool = True):
        self.cfg = cfg
        self.make_thumbs = make_thumbs
        self.prev_sig: np.ndarray | None = None
        self.last: Keyframe | None = None
        self.pending: _Pending | None = None
        self.motion_hist: deque[float] = deque(maxlen=50)     # ~10 s at 5 fps
        self.sharp_hist: deque[float] = deque(maxlen=50)
        self.next_id = 0
        self.last_motion = 0.0
        self.last_change_t = 0.0          # last time the scene was moving/changing (for adaptive fps)
        self.provisional = False          # last keyframe was taken mid-motion
        self.calm_run = 0                 # consecutive frames with motion below the settle threshold
        # counters
        self.frames_in = 0
        self.kept = 0
        self.analyze_ms: list[float] = []
        self.encode_ms: list[float] = []

    # thresholds adapt to the camera's noise floor
    def _thresholds(self) -> tuple[float, float]:
        floor = float(np.median(self.motion_hist)) if len(self.motion_hist) >= 5 else 0.0
        return (max(self.cfg.change_threshold, self.cfg.noise_mult * floor),
                max(self.cfg.settle_threshold, 2.0 * floor))

    def process(self, t: float, jpeg: bytes) -> Keyframe | None:
        t0 = time.perf_counter()
        gray = decode_small(jpeg)
        sig = signature(gray)
        sharp = sharpness(gray)
        self.frames_in += 1

        motion = distance(sig, self.prev_sig)[0] if self.prev_sig is not None else 0.0
        self.prev_sig = sig
        th_change, th_settle = self._thresholds()
        self.motion_hist.append(motion)
        self.sharp_hist.append(sharp)
        self.last_motion = motion
        if motion >= th_settle:
            self.last_change_t = t
            self.calm_run = 0
        else:
            self.calm_run += 1
        self.analyze_ms.append((time.perf_counter() - t0) * 1000)

        if self.last is None:
            return self._keep(t, jpeg, sig, sharp, "first")

        local, bright = distance(sig, self.last.sig)
        novel = local >= th_change or bright >= self.cfg.bright_threshold
        since_keep = t - self.last.t

        if novel:
            self.last_change_t = t
            p = self.pending
            if p is None:
                p = self.pending = _Pending(t, sharp, jpeg, sig, t)
            elif sharp > p.best_sharp:
                p.best_sharp, p.best_jpeg, p.best_sig, p.best_t = sharp, jpeg, sig, t
            if since_keep < self.cfg.min_interval_s:
                return None
            if self.calm_run >= self.cfg.settle_frames and t > p.start:   # scene settled on new content
                self.pending = None
                return self._keep(t, jpeg, sig, sharp, "change")
            if (t - p.start) * 1000 >= self.cfg.max_settle_ms:  # still moving: take the sharpest so far
                self.pending = None
                return self._keep(p.best_t, p.best_jpeg, p.best_sig, p.best_sharp, "change_timeout")
            return None

        self.pending = None
        # The last keyframe was taken mid-motion (timeout/flush). Once the scene settles, replace it
        # with a clean frame if it looks any different, so the buffer holds the settled scene.
        if self.provisional and self.calm_run >= self.cfg.settle_frames and since_keep >= self.cfg.min_interval_s:
            if local >= th_settle or sharp > 1.3 * self.last.sharp:   # different, or a sharper copy
                return self._keep(t, jpeg, sig, sharp, "settled")
            self.provisional = False
        if since_keep >= self.cfg.heartbeat_s and motion < th_settle:
            med_sharp = float(np.median(self.sharp_hist))
            if sharp >= 0.5 * med_sharp:
                return self._keep(t, jpeg, sig, sharp, "heartbeat")
        return None

    def flush(self) -> Keyframe | None:
        """Called at end of the user's turn: if a change is in progress, keep its best frame now
        so the VLM sees the CURRENT scene, not the one before the change."""
        p = self.pending
        if p is None:
            return None
        self.pending = None
        return self._keep(p.best_t, p.best_jpeg, p.best_sig, p.best_sharp, "flush")

    def _keep(self, t: float, jpeg: bytes, sig: np.ndarray, sharp: float, reason: str) -> Keyframe:
        t0 = time.perf_counter()
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        im.thumbnail((self.cfg.max_side, self.cfg.max_side), Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=self.cfg.jpeg_quality)
        out = buf.getvalue()
        thumb = ""
        if self.make_thumbs:
            th = im.copy()
            th.thumbnail((160, 160))
            tb = io.BytesIO()
            th.save(tb, "JPEG", quality=60)
            thumb = base64.b64encode(tb.getvalue()).decode()
        kf = Keyframe(self.next_id, t, reason, out, base64.b64encode(out).decode(), im.width, im.height,
                      estimate_tokens(im.width, im.height, self.cfg.patch_px, self.cfg.tokens_per_image), sig, sharp, thumb)
        self.next_id += 1
        self.kept += 1
        self.last = kf
        self.provisional = reason in ("change_timeout", "flush")
        self.encode_ms.append((time.perf_counter() - t0) * 1000)
        return kf


# ---------------------------------------------------------------------------- buffer + selection
class KeyframeBuffer:
    def __init__(self, size: int):
        self.frames: deque[Keyframe] = deque(maxlen=size)

    def add(self, kf: Keyframe) -> None:
        self.frames.append(kf)

    @property
    def latest(self) -> Keyframe | None:
        return self.frames[-1] if self.frames else None

    def select_for_turn(self, t_start: float, t_end: float, max_images: int, lookback_s: float,
                        min_distance: float) -> list[Keyframe]:
        """Always include the newest keyframe (= what the camera shows now). Then add the keyframes
        from during the turn (plus lookback) that differ MOST from what is already chosen, so
        "this one ... and now this one" references are covered without sending near-duplicates."""
        if not self.frames:
            return []
        newest = self.frames[-1]
        chosen = [newest]
        cands = [k for k in self.frames if k is not newest and t_start - lookback_s <= k.t <= t_end]
        # also what the camera was showing when the user STARTED talking (kept before the window)
        before = [k for k in self.frames if k.t < t_start - lookback_s]
        if before and before[-1] is not newest:
            cands.append(before[-1])
        while len(chosen) < max_images and cands:
            scored = [(min(distance(k.sig, c.sig)[0] for c in chosen), k) for k in cands]
            best_d, best = max(scored, key=lambda x: x[0])
            if best_d < min_distance:
                break
            chosen.append(best)
            cands.remove(best)
        return sorted(chosen, key=lambda k: k.t)
