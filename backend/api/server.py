"""
NeuroViz Backend — FastAPI WebSocket Server
===========================================
Endpoints:
  GET  /models          — list all available models
  POST /load            — load a model (returns model_info)
  POST /unload          — unload current model
  GET  /health          — health + loaded model info
  WS   /ws/generate     — stream ActivationSnapshots for a prompt

WebSocket protocol (client → server):
  { "prompt": str, "max_new_tokens": int, "temperature": float, "top_p": float }

WebSocket protocol (server → client), one message per token:
  { "type": "model_info", ... }    ← sent once at connection open
  { "type": "status", ... }        ← "generating" status
  { "type": "snapshot", ... }      ← one per generated token
  { "type": "done", ... }          ← generation complete
  { "type": "error", ... }         ← on exception
"""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Optional

import psutil
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ..core.capture_engine import CaptureEngine
from ..core.model_loader import load_model, unload_model, get_device
from ..core.model_registry import list_models
from ..core.steering_engine import SteeringEngine
from .steering_routes import router as steer_router, set_engine as set_steer_engine
from ..core.serializer import (
    serialize_snapshot,
    serialize_model_info,
    serialize_error,
    serialize_done,
    serialize_status,
)


# ─────────────────────────────────────────────────────────────────────────────
# App state
# ─────────────────────────────────────────────────────────────────────────────

class AppState:
    model = None
    tokenizer = None
    engine: Optional[CaptureEngine] = None
    steering: Optional[SteeringEngine] = None
    model_cfg = None
    model_name: str = ""
    device: str = "cpu"
    is_generating: bool = False


state = AppState()


# ─────────────────────────────────────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Server] NeuroViz backend starting...")
    yield
    print("[Server] Shutting down...")
    if state.engine:
        state.engine.detach()
    if state.model:
        unload_model(state.model, state.tokenizer)


app = FastAPI(
    title="NeuroViz",
    description="Real-time LLM neural activation visualizer",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(steer_router, prefix="/steer", tags=["Steering"])


# ─────────────────────────────────────────────────────────────────────────────
# REST endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    mem = psutil.virtual_memory()
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "vram_total_gb": round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2
            ),
            "vram_used_gb": round(
                torch.cuda.memory_allocated(0) / 1e9, 2
            ),
        }
    return {
        "status": "ok",
        "device": get_device(),
        "loaded_model": state.model_name or None,
        "is_generating": state.is_generating,
        "ram_used_gb": round(mem.used / 1e9, 2),
        "ram_total_gb": round(mem.total / 1e9, 2),
        "gpu": gpu_info,
    }


@app.get("/models")
def get_models():
    return {"models": list_models()}


class LoadRequest(BaseModel):
    model_name: str
    quantize_4bit: bool = False
    hf_token: Optional[str] = None
    top_k: int = 64
    capture_hidden: bool = True


@app.post("/load")
def load(req: LoadRequest):
    global state

    if state.is_generating:
        return {"error": "Cannot load while generating. Stop generation first."}

    # Unload existing model
    if state.model is not None:
        if state.engine:
            state.engine.detach()
        unload_model(state.model, state.tokenizer)
        state.model = state.tokenizer = state.engine = state.model_cfg = None
        state.model_name = ""

    # Load new model
    model, tokenizer, cfg, device = load_model(
        model_name=req.model_name,
        quantize_4bit=req.quantize_4bit,
        hf_token=req.hf_token,
    )

    engine = CaptureEngine(
        model=model,
        tokenizer=tokenizer,
        top_k=req.top_k,
        capture_hidden=req.capture_hidden,
        device=device,
    )
    engine.attach()

    steering = SteeringEngine()
    steering.attach(engine._layers)
    set_steer_engine(steering)

    state.model = model
    state.tokenizer = tokenizer
    state.engine = engine
    state.steering = steering
    state.model_cfg = cfg
    state.model_name = req.model_name
    state.device = device

    return serialize_model_info(cfg, req.model_name)


@app.post("/unload")
def unload():
    if state.is_generating:
        return {"error": "Stop generation before unloading."}
    if state.model is None:
        return {"message": "No model loaded."}

    state.engine.detach()
    if state.steering:
        state.steering.detach()
    unload_model(state.model, state.tokenizer)
    state.model = state.tokenizer = state.engine = state.model_cfg = state.steering = None
    state.model_name = ""
    return {"message": "Model unloaded."}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket generation endpoint
# ─────────────────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9


@app.websocket("/ws/generate")
async def ws_generate(websocket: WebSocket):
    await websocket.accept()

    try:
        # Send model info immediately so frontend can initialize panels
        if state.model_cfg:
            await websocket.send_json(
                serialize_model_info(state.model_cfg, state.model_name)
            )
        else:
            await websocket.send_json(
                serialize_error("No model loaded. POST /load first.")
            )
            return

        # Wait for generation request
        raw = await websocket.receive_text()
        req_data = json.loads(raw)
        req = GenerateRequest(**req_data)

        if state.is_generating:
            await websocket.send_json(
                serialize_error("Already generating. Wait for current run to finish.")
            )
            return

        state.is_generating = True
        await websocket.send_json(
            serialize_status("generating", f"Prompt: {req.prompt[:80]}...")
        )

        t_start = time.perf_counter()
        total_steps = 0

        # Run generation in thread pool so we don't block the event loop
        loop = asyncio.get_event_loop()

        def _run_generation():
            return list(
                state.engine.generate(
                    prompt=req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                )
            )

        # Stream snapshots — we batch the generation but yield async
        # For true streaming, we use a queue fed from a thread
        import queue
        import threading

        q: queue.Queue = queue.Queue()
        SENTINEL = object()

        def producer():
            try:
                for snap in state.engine.generate(
                    prompt=req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                ):
                    q.put(snap)
            except Exception as e:
                q.put(e)
            finally:
                q.put(SENTINEL)

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()

        while True:
            # Poll queue without blocking the event loop
            try:
                item = await loop.run_in_executor(None, q.get, True, 0.05)
            except queue.Empty:
                continue

            if item is SENTINEL:
                break

            if isinstance(item, Exception):
                await websocket.send_json(serialize_error(str(item)))
                break

            payload = serialize_snapshot(item)
            await websocket.send_json(payload)
            total_steps += 1

        thread.join(timeout=5)
        total_ms = (time.perf_counter() - t_start) * 1000
        await websocket.send_json(serialize_done(total_steps, total_ms))

    except WebSocketDisconnect:
        print("[WS] Client disconnected")
    except Exception as e:
        print(f"[WS] Error: {e}")
        try:
            await websocket.send_json(serialize_error(str(e)))
        except Exception:
            pass
    finally:
        state.is_generating = False
