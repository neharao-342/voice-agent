"""Entry point.  Run:  uvicorn server.app.main:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000 in Chrome."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

import asyncio

from .config import settings
from .llm import make_client
from .session import Session
from .tts import load_tts
from .vad import SileroModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["vad_model"] = SileroModel(settings.vad_model_path)     # load once, share across sessions
    state["active"] = 0
    log.info("VAD model loaded from %s", settings.vad_model_path)
    # Phase 3: model clients, loaded/connected once and shared by all sessions
    state["tts"] = await asyncio.to_thread(load_tts, settings.tts)
    llm = make_client(settings.llm)
    try:
        rtt = await llm.warm()
        log.info("LLM provider %s ready (network round-trip %.0f ms)", llm.name, rtt)
    except Exception as e:
        log.error("could not reach %s at startup: %r (will retry on first turn)", llm.name, e)
    llm.start_keepalive()
    state["llm"] = llm
    if llm.name == "mock":
        log.warning("MOCK MODE: no GROQ_API_KEY set; replies are canned. Put GROQ_API_KEY in .env for real models.")
    yield
    await llm.aclose()


app = FastAPI(title="Realtime Multimodal Voice Agent", lifespan=lifespan)


@app.get("/health")
async def health():
    llm, tts = state.get("llm"), state.get("tts")
    return {"ok": True, "active_sessions": state.get("active", 0), "vad": settings.vad.__dict__,
            "llm": getattr(llm, "name", None), "vlm_model": settings.llm.vlm_model,
            "llm_rtt_ms": getattr(llm, "last_rtt_ms", None), "tts": getattr(tts, "name", None)}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = Session(ws, state["vad_model"], settings, state["llm"], state["tts"])
    state["active"] += 1
    log.info("[%s] connected from %s", session.id, ws.client)
    try:
        await session.run()
    finally:
        state["active"] -= 1


# Serve the browser client from the same origin (must be mounted last).
app.mount("/", StaticFiles(directory=settings.client_dir, html=True), name="client")
