"""Reference-based echo estimate for barge-in (Phase 4).

The server knows exactly which TTS audio it sent and when playback started, so for every
32 ms mic frame it can ask: "how loud would the agent's own voice be in the mic right now,
if it leaks from the speakers?" That prediction gates barge-in: a frame only counts as the
user interrupting if it is clearly louder than the predicted echo.

Each frame we store (mic RMS, playback position). Over the last ~2 s, we try every delay
L = 0..max_lag frames (network + audio device + acoustic path) and pick the delay where the
mic envelope correlates best with the reference envelope. The least-squares gain at that
delay is the echo coupling:
    headphones / good echo cancellation -> mic doesn't follow the reference -> coupling ~ 0
    loud speakers, no cancellation      -> mic follows the reference         -> coupling ~ leak
The learned coupling carries over to the next turn as its prior (same room, same device).
"""
from __future__ import annotations

from collections import deque

import numpy as np


class EchoEstimator:
    def __init__(self, max_lag_frames: int = 10, history: int = 64, prior: float = 0.5, min_frames: int = 10,
                 min_corr: float = 0.3):
        self.max_lag = max_lag_frames
        self.hist: deque[tuple[float, int]] = deque(maxlen=history)
        self.prior = prior
        self.min_frames = min_frames
        self.min_corr = min_corr
        self.coupling = prior
        self.lag = 0
        self.learned = False

    def reset_turn(self) -> None:
        """New agent turn: playback positions restart at 0. Keep the learned coupling as the prior."""
        if self.learned:
            self.prior = self.coupling
        self.hist.clear()
        self.learned = False

    def predict(self, mic_rms: float, k: int, env: list[float], learn: bool = True) -> float:
        """Predicted echo RMS for the mic frame at playback position k (32 ms frames)."""
        if learn:
            self.hist.append((mic_rms, k))
        if len(self.hist) >= self.min_frames and env:
            self._fit(env)
        if not self.learned:                      # not enough evidence yet: conservative window max
            lo, hi = max(0, k - self.max_lag), min(len(env), k + 1)
            return self.prior * (max(env[lo:hi]) if hi > lo else 0.0)
        j = k - self.lag
        lo, hi = max(0, j - 1), min(len(env), j + 2)       # +-1 frame tolerance
        return self.coupling * (max(env[lo:hi]) if hi > lo else 0.0)

    def _fit(self, env: list[float]) -> None:
        e = np.asarray(env, dtype=np.float32)
        m_all = np.array([h[0] for h in self.hist], dtype=np.float32)
        k_all = np.array([h[1] for h in self.hist])
        best = None
        for lag in range(self.max_lag + 1):
            idx = k_all - lag
            ok = (idx >= 0) & (idx < len(e))
            if ok.sum() < self.min_frames:
                continue
            m, r = m_all[ok], e[idx[ok]]
            rr = float(r @ r)
            if rr < 1e-6:
                continue
            gain = float(m @ r) / rr
            mc, rc = m - m.mean(), r - r.mean()
            denom = float(np.sqrt((mc @ mc) * (rc @ rc)))
            corr = float(mc @ rc) / denom if denom > 1e-9 else 0.0
            if best is None or corr > best[0]:
                best = (corr, lag, gain)
        if best is None:
            return
        corr, lag, gain = best
        self.learned = True
        if corr < self.min_corr:                  # mic doesn't follow the agent's voice: no echo path
            self.coupling, self.lag = 0.0, 0
        else:
            self.coupling, self.lag = float(np.clip(gain, 0.0, 2.0)), lag
