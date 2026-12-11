"""Tiny async publish/subscribe bus.

Every pipeline stage talks to the others only through this bus (plus its own
input queue). That keeps ingestion, VAD, inference and playback decoupled:
a later phase can subscribe to "speech_end" without touching the VAD code.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    name: str
    data: dict[str, Any] = field(default_factory=dict)
    t: float = field(default_factory=time.perf_counter)   # server monotonic seconds


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[set[str] | None, asyncio.Queue[Event]]] = []

    def subscribe(self, names: set[str] | None = None, maxsize: int = 1000) -> asyncio.Queue[Event]:
        """names=None subscribes to everything."""
        q: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self._subs.append((names, q))
        return q

    def publish(self, name: str, **data: Any) -> Event:
        ev = Event(name, data)
        for names, q in self._subs:
            if names is None or name in names:
                if q.full():                       # never block the publisher; drop oldest
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait(ev)
        return ev
