"""
Steering routes — mount these onto the FastAPI app in server.py.

Usage in server.py:
    from ..core.steering_engine import SteeringEngine
    from .steering_routes import router as steer_router
    app.include_router(steer_router, prefix="/steer")
"""

from fastapi import APIRouter
from pydantic import BaseModel
from typing import Literal, Optional

router = APIRouter()

# We store the engine reference here; server.py assigns it after model load
_steering_engine = None


def set_engine(engine):
    global _steering_engine
    _steering_engine = engine


class SteerRequest(BaseModel):
    layer_idx: int
    neuron_idx: int
    delta: float
    mode: Literal["add", "set", "scale"] = "add"


class RemoveRequest(BaseModel):
    layer_idx: int
    neuron_idx: int


@router.get("")
def list_steers():
    if _steering_engine is None:
        return {"steers": []}
    return {
        "steers": [
            {
                "layer_idx": d.layer_idx,
                "neuron_idx": d.neuron_idx,
                "delta": d.delta,
                "mode": d.mode,
            }
            for d in _steering_engine.directives
        ]
    }


@router.post("")
def add_steer(req: SteerRequest):
    if _steering_engine is None:
        return {"error": "No model loaded"}
    from ..core.steering_engine import SteerDirective
    _steering_engine.add(
        SteerDirective(
            layer_idx=req.layer_idx,
            neuron_idx=req.neuron_idx,
            delta=req.delta,
            mode=req.mode,
        )
    )
    return {"status": "added", "active": len(_steering_engine.directives)}


@router.delete("")
def remove_steer(req: RemoveRequest):
    if _steering_engine is None:
        return {"error": "No model loaded"}
    _steering_engine.remove(req.layer_idx, req.neuron_idx)
    return {"status": "removed", "active": len(_steering_engine.directives)}


@router.delete("/all")
def clear_steers():
    if _steering_engine is None:
        return {"error": "No model loaded"}
    _steering_engine.clear()
    return {"status": "cleared"}
