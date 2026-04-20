"""
Model Loader
============
Loads a model from the registry onto the available device.
Returns (model, tokenizer) ready for CaptureEngine.

Handles:
  • CPU / CUDA / MPS (Apple Silicon) device selection
  • 4-bit quantization (bitsandbytes) for VRAM-constrained systems
  • HuggingFace auth token for gated models
  • Post-load config extraction (num_layers, hidden_size, num_heads)
"""

import os
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from .model_registry import ModelConfig, get_model_config


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(
    model_name: str,
    quantize_4bit: bool = False,
    hf_token: Optional[str] = None,
    device_override: Optional[str] = None,
) -> tuple:
    """
    Load a model by registry name.

    Returns:
        (model, tokenizer, config, device)
    """
    cfg = get_model_config(model_name)
    device = device_override or get_device()

    print(f"[Loader] Loading '{model_name}' ({cfg.hf_id})")
    print(f"[Loader] Device: {device} | 4-bit: {quantize_4bit}")

    # HuggingFace auth
    token = hf_token or os.getenv("HF_TOKEN")
    if cfg.requires_auth and not token:
        raise RuntimeError(
            f"Model '{model_name}' requires a HuggingFace token. "
            "Set HF_TOKEN env var or pass hf_token= parameter."
        )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.hf_id,
        token=token,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Quantization config
    bnb_config = None
    if quantize_4bit and device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    # Load model
    dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(cfg.dtype, torch.float16)

    model_kwargs = dict(
        pretrained_model_name_or_path=cfg.hf_id,
        token=token,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        output_attentions=True,     # CRITICAL: expose attn weights to hooks
    )

    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    elif device == "cpu":
        model_kwargs["torch_dtype"] = torch.float32
    else:
        model_kwargs["device_map"] = device

    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
    model.eval()

    # Enrich config with actual model dimensions
    mc = model.config
    cfg.num_layers = getattr(mc, "num_hidden_layers", cfg.num_layers)
    cfg.num_heads = getattr(mc, "num_attention_heads", cfg.num_heads)
    cfg.hidden_size = getattr(mc, "hidden_size", cfg.hidden_size)

    print(
        f"[Loader] Ready — "
        f"layers={cfg.num_layers} | "
        f"heads={cfg.num_heads} | "
        f"hidden={cfg.hidden_size}"
    )

    return model, tokenizer, cfg, device


def unload_model(model, tokenizer):
    """Free GPU/CPU memory."""
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()
    print("[Loader] Model unloaded and memory freed.")
