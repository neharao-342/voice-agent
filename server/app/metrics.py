"""Per-session JSONL logger. One line per event, so you can compute latency
percentiles later with scripts/ (and paste the numbers into your report)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class SessionLog:
    def __init__(self, log_dir: Path, session_id: str):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"session-{session_id}.jsonl"
        self._f = self.path.open("a", buffering=1, encoding="utf-8")   # line-buffered
        self._t0 = time.perf_counter()

    def write(self, name: str, **data: Any) -> None:
        rec = {"t_ms": round((time.perf_counter() - self._t0) * 1000, 2), "event": name}
        rec.update({k: v for k, v in data.items()
                    if not k.startswith("_") and not isinstance(v, (bytes, bytearray))})
        self._f.write(json.dumps(rec, default=str) + "\n")

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


class RollingStat:
    """Running count / mean / max for timing a hot loop without storing everything."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, v: float) -> None:
        self.n += 1
        self.total += v
        self.max = max(self.max, v)

    @property
    def mean(self) -> float:
        return self.total / self.n if self.n else 0.0
