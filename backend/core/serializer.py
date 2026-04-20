"""
Serializer
==========
Converts ActivationSnapshot → JSON-serializable dict for WebSocket streaming.

Design goals:
  • Small payload — only send what the frontend needs per panel
  • Float precision — 4 decimal places is enough for visualization
  • numpy arrays → plain Python lists
  • Fast — called every token generation step
"""

import numpy as np
from .capture_engine import ActivationSnapshot, LayerSnapshot


def _arr(a: np.ndarray | None, decimals: int = 4) -> list | None:
    """Convert numpy array to rounded Python list."""
    if a is None:
        return None
    return np.round(a, decimals).tolist()


def _serialize_layer(ls: LayerSnapshot) -> dict:
    return {
        "layer_idx": ls.layer_idx,
        # Top-K MLP activations (indices + values) — for heatmap panel
        "mlp_top_k_indices": (
            ls.mlp_top_k_indices.tolist()
            if ls.mlp_top_k_indices is not None else None
        ),
        "mlp_top_k_values": _arr(ls.mlp_top_k_values),
        # Mean attention over all heads — for arc panel
        "attn_weights_mean": _arr(ls.attn_weights_mean),
        # Per-head attention — for head explorer panel
        "attn_weights_per_head": _arr(ls.attn_weights_per_head),
        # Timing
        "attn_time_ms": round(ls.attn_time_ms, 3),
        "mlp_time_ms": round(ls.mlp_time_ms, 3),
        "total_time_ms": round(ls.total_time_ms, 3),
    }


def serialize_snapshot(snap: ActivationSnapshot) -> dict:
    """
    Full snapshot → dict.

    Shape of returned dict:
    {
      "type": "snapshot",
      "step": int,
      "token_id": int,
      "token_str": str,
      "input_token_ids": [int, ...],
      "step_time_ms": float,
      "top_logits": [["token", prob], ...],
      "logit_lens": [[layer_idx, "token", prob], ...],
      "layers": [ { ...LayerSnapshot fields... }, ... ]
    }
    """
    return {
        "type": "snapshot",
        "step": snap.step,
        "token_id": snap.token_id,
        "token_str": snap.token_str,
        "input_token_ids": snap.input_token_ids,
        "step_time_ms": round(snap.step_time_ms, 3),
        "top_logits": snap.top_logits,
        "logit_lens": snap.logit_lens,
        "layers": [_serialize_layer(ls) for ls in snap.layers],
    }


def serialize_model_info(cfg, model_name: str) -> dict:
    """Emit once when model is loaded, so frontend knows dimensions."""
    return {
        "type": "model_info",
        "model_name": model_name,
        "hf_id": cfg.hf_id,
        "num_layers": cfg.num_layers,
        "num_heads": cfg.num_heads,
        "hidden_size": cfg.hidden_size,
        "family": cfg.family,
    }


def serialize_error(message: str) -> dict:
    return {"type": "error", "message": message}


def serialize_done(total_steps: int, total_ms: float) -> dict:
    return {
        "type": "done",
        "total_steps": total_steps,
        "total_ms": round(total_ms, 2),
    }


def serialize_status(status: str, detail: str = "") -> dict:
    return {"type": "status", "status": status, "detail": detail}
