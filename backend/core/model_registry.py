"""
Model Registry
Centralized map of supported models → HuggingFace IDs + architecture hints.
Adding a new model = one dict entry. No other code changes needed.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    hf_id: str                        # HuggingFace model ID
    family: str                       # Architecture family
    num_layers: Optional[int] = None  # Resolved at load time if None
    num_heads: Optional[int] = None
    hidden_size: Optional[int] = None
    description: str = ""
    requires_auth: bool = False       # Needs HF token (e.g. gated models)
    dtype: str = "float16"            # Default load dtype


REGISTRY: dict[str, ModelConfig] = {
    # ── Llama family ──────────────────────────────────────────────────
    "llama-3.2-1b": ModelConfig(
        hf_id="meta-llama/Llama-3.2-1B",
        family="llama",
        description="Llama 3.2 1B — lightweight, great for demo",
        requires_auth=True,
    ),
    "llama-3.1-8b": ModelConfig(
        hf_id="meta-llama/Llama-3.1-8B",
        family="llama",
        description="Llama 3.1 8B — balanced speed and depth",
        requires_auth=True,
    ),

    # ── DeepSeek family ───────────────────────────────────────────────
    "deepseek-r1-1.5b": ModelConfig(
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        family="qwen2",
        description="DeepSeek R1 1.5B distill — reasoning model",
    ),
    "deepseek-r1-7b": ModelConfig(
        hf_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        family="qwen2",
        description="DeepSeek R1 7B distill",
    ),

    # ── Mistral family ────────────────────────────────────────────────
    "mistral-7b": ModelConfig(
        hf_id="mistralai/Mistral-7B-v0.3",
        family="mistral",
        description="Mistral 7B — efficient and capable",
    ),

    # ── Microsoft Phi family ──────────────────────────────────────────
    "phi-3-mini": ModelConfig(
        hf_id="microsoft/Phi-3-mini-4k-instruct",
        family="phi3",
        description="Phi-3 Mini 3.8B — tiny but strong",
    ),

    # ── Google Gemma family ───────────────────────────────────────────
    "gemma-2-2b": ModelConfig(
        hf_id="google/gemma-2-2b",
        family="gemma2",
        description="Gemma 2 2B — Google open model",
        requires_auth=True,
    ),

    # ── Qwen family ───────────────────────────────────────────────────
    "qwen2.5-1.5b": ModelConfig(
        hf_id="Qwen/Qwen2.5-1.5B-Instruct",
        family="qwen2",
        description="Qwen 2.5 1.5B — Alibaba open model",
    ),
    "qwen2.5-7b": ModelConfig(
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        family="qwen2",
        description="Qwen 2.5 7B",
    ),
}


def get_model_config(name: str) -> ModelConfig:
    key = name.lower().strip()
    if key not in REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available: {', '.join(REGISTRY.keys())}"
        )
    return REGISTRY[key]


def list_models() -> list[dict]:
    return [
        {
            "id": k,
            "hf_id": v.hf_id,
            "family": v.family,
            "description": v.description,
            "requires_auth": v.requires_auth,
        }
        for k, v in REGISTRY.items()
    ]
