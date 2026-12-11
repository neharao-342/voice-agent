"""Speech-to-text + vision-language model clients.

GroqClient  real models on GroqCloud (free tier):
              STT: whisper-large-v3-turbo   (POST /audio/transcriptions)
              VLM: qwen/qwen3.8-27b          (POST /chat/completions, stream=true, images as base64)
            One shared HTTP/2 connection, opened at startup and kept warm with a cheap
            request every LLM_KEEPALIVE_S, so no TCP/TLS handshake lands on the critical path.
MockClient  same interface with simulated latencies, so the whole pipeline can be run and
            tested without an API key (LLM_PROVIDER=mock).
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import time
import wave
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

from .config import LLMConfig

log = logging.getLogger("llm")


@dataclass
class StreamStats:
    ttft_ms: float | None = None            # request sent -> first content token
    total_ms: float = 0.0
    prompt_tokens: int | None = None        # as reported by the API
    completion_tokens: int | None = None
    extra: dict = field(default_factory=dict)


def pcm16_to_wav(pcm: bytes, sr: int = 16000) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return b.getvalue()


class GroqClient:
    name = "groq"

    def __init__(self, cfg: LLMConfig):
        if not cfg.api_key:
            raise RuntimeError("GROQ_API_KEY is not set (put it in .env)")
        self.cfg = cfg
        try:
            import h2  # noqa: F401
            http2 = True
        except ImportError:
            http2 = False
        self.http = httpx.AsyncClient(
            base_url=cfg.base_url, http2=http2,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=httpx.Timeout(cfg.timeout_s, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=10, keepalive_expiry=120))
        self._keepalive_task: asyncio.Task | None = None
        self.last_rtt_ms: float | None = None

    async def warm(self) -> float:
        """Open the connection now (and measure network round-trip) instead of during a user turn."""
        t0 = time.perf_counter()
        r = await self.http.get("/models")
        r.raise_for_status()
        self.last_rtt_ms = (time.perf_counter() - t0) * 1000
        return self.last_rtt_ms

    def start_keepalive(self) -> None:
        async def loop():
            while True:
                await asyncio.sleep(self.cfg.keepalive_s)
                try:
                    await self.warm()
                except Exception as e:   # network blip: next turn will reconnect
                    log.warning("keepalive failed: %r", e)
        self._keepalive_task = asyncio.create_task(loop())

    async def transcribe(self, pcm16: bytes, sr: int = 16000) -> str:
        files = {"file": ("audio.wav", pcm16_to_wav(pcm16, sr), "audio/wav")}
        data = {"model": self.cfg.stt_model, "response_format": "json", "temperature": "0"}
        if self.cfg.stt_language:
            data["language"] = self.cfg.stt_language     # Groq: setting language improves latency
        r = await self.http.post("/audio/transcriptions", data=data, files=files)
        if r.status_code >= 400:
            raise RuntimeError(f"STT {r.status_code}: {r.text[:300]}")
        return r.json().get("text", "").strip()

    async def chat_stream(self, messages: list[dict], stats: StreamStats) -> AsyncIterator[str]:
        body = {
            "model": self.cfg.vlm_model, "messages": messages, "stream": True,
            "temperature": self.cfg.temperature, "max_completion_tokens": self.cfg.max_tokens,
        }
        if self.cfg.reasoning_effort:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        t0 = time.perf_counter()
        async with self.http.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code >= 400:
                err = (await r.aread()).decode(errors="replace")
                raise RuntimeError(f"VLM {r.status_code}: {err[:400]}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage")
                if usage:
                    stats.prompt_tokens = usage.get("prompt_tokens")
                    stats.completion_tokens = usage.get("completion_tokens")
                for ch in chunk.get("choices") or []:
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        if stats.ttft_ms is None:
                            stats.ttft_ms = (time.perf_counter() - t0) * 1000
                        yield delta
        stats.total_ms = (time.perf_counter() - t0) * 1000

    async def aclose(self) -> None:
        if self._keepalive_task:
            self._keepalive_task.cancel()
        await self.http.aclose()


class MockClient:
    """No network. Lets you test VAD -> STT -> VLM -> TTS -> playback plumbing and cancellation."""
    name = "mock"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.last_rtt_ms = 0.0

    async def warm(self) -> float:
        return 0.0

    def start_keepalive(self) -> None:
        pass

    async def transcribe(self, pcm16: bytes, sr: int = 16000) -> str:
        await asyncio.sleep(self.cfg.mock_stt_ms / 1000)
        secs = len(pcm16) / 2 / sr
        return f"(mock transcript of {secs:.1f} seconds of speech)"

    async def chat_stream(self, messages: list[dict], stats: StreamStats) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        n_img = sum(1 for p in messages[-1]["content"] if isinstance(p, dict) and p.get("type") == "image_url")
        text = (f"This is mock mode, so I can't really see, but I received {n_img} image"
                f"{'' if n_img == 1 else 's'} from your camera. Add a Groq API key to get real answers.")
        await asyncio.sleep(self.cfg.mock_ttft_ms / 1000)
        stats.ttft_ms = (time.perf_counter() - t0) * 1000
        words = text.split(" ")
        for i, w in enumerate(words):
            yield (w if i == 0 else " " + w)
            await asyncio.sleep(1.3 / self.cfg.mock_tokens_per_s)
        stats.prompt_tokens = None
        stats.completion_tokens = int(len(words) * 1.3)
        stats.total_ms = (time.perf_counter() - t0) * 1000

    async def aclose(self) -> None:
        pass


def make_client(cfg: LLMConfig):
    return GroqClient(cfg) if cfg.provider == "groq" else MockClient(cfg)
