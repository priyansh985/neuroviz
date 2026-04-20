"""
Capture Engine
==============
The core of NeuroViz. Attaches PyTorch forward hooks to every transformer
layer in a loaded model. On each forward pass (one per generated token),
hooks fire and fill a structured ActivationSnapshot.

Architecture-agnostic: works with Llama, Mistral, Phi, Gemma, Qwen, DeepSeek
and any future model that follows standard HuggingFace transformer layout.

Hook targets per layer:
  • Attention module  → raw attention weights (B, H, T, T)
  • MLP module        → post-activation neuron values
  • Full layer output → residual stream hidden state
  • Layer norm        → (optional, for logit lens)

Timing: wall-clock nanosecond stamps bracket each module's forward call.
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class LayerSnapshot:
    """All captured data for one transformer layer, one token step."""
    layer_idx: int

    # MLP neuron activations — shape (hidden_size,) top-K compressed
    mlp_activations: Optional[np.ndarray] = None       # raw float32 values
    mlp_top_k_indices: Optional[np.ndarray] = None     # int32 indices
    mlp_top_k_values: Optional[np.ndarray] = None      # float32 magnitudes

    # Attention — averaged across heads for heatmap, per-head for arc view
    attn_weights_mean: Optional[np.ndarray] = None     # (T,) mean over heads
    attn_weights_per_head: Optional[np.ndarray] = None # (H, T) per head

    # Residual stream hidden state — used for logit lens
    hidden_state: Optional[np.ndarray] = None          # (hidden_size,)

    # Timing
    mlp_time_ms: float = 0.0
    attn_time_ms: float = 0.0
    total_time_ms: float = 0.0


@dataclass
class ActivationSnapshot:
    """Complete capture for one generation step (one output token)."""
    step: int                          # token generation index (0-based)
    token_id: int                      # generated token id
    token_str: str                     # decoded token string
    input_token_ids: list[int] = field(default_factory=list)

    layers: list[LayerSnapshot] = field(default_factory=list)

    # Top-5 next token predictions at final layer
    top_logits: list[tuple[str, float]] = field(default_factory=list)

    # Logit lens — per-layer top predicted token
    logit_lens: list[tuple[int, str, float]] = field(default_factory=list)

    # Total step timing
    step_time_ms: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Architecture detector
# ─────────────────────────────────────────────────────────────────────────────

def _find_transformer_layers(model: nn.Module) -> list[nn.Module]:
    """
    Heuristically locate the stack of transformer decoder layers.
    Checks the most common attribute names used across model families.
    """
    candidates = [
        # Llama / Mistral / Gemma / DeepSeek
        lambda m: m.model.layers,
        # GPT-2 / GPT-Neo
        lambda m: m.transformer.h,
        # Phi
        lambda m: m.model.layers,
        # Falcon
        lambda m: m.transformer.h,
        # OPT
        lambda m: m.model.decoder.layers,
        # BLOOM
        lambda m: m.transformer.h,
    ]
    for fn in candidates:
        try:
            layers = fn(model)
            if layers and len(layers) > 0:
                return list(layers)
        except AttributeError:
            continue
    raise RuntimeError(
        "Could not locate transformer layer stack. "
        "Model architecture may not be supported yet."
    )


def _find_attn_module(layer: nn.Module) -> Optional[nn.Module]:
    """Find the self-attention sub-module inside a decoder layer."""
    for name in ("self_attn", "attn", "attention", "self_attention"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


def _find_mlp_module(layer: nn.Module) -> Optional[nn.Module]:
    """Find the MLP / feedforward sub-module inside a decoder layer."""
    for name in ("mlp", "feed_forward", "ffn", "feedforward", "fc"):
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Capture engine
# ─────────────────────────────────────────────────────────────────────────────

class CaptureEngine:
    """
    Attaches hooks to a loaded HuggingFace model and collects
    ActivationSnapshots during generation.

    Usage:
        engine = CaptureEngine(model, tokenizer, top_k=64)
        engine.attach()

        for snapshot in engine.generate("Why is the sky blue?", max_new_tokens=50):
            yield snapshot          # one per generated token

        engine.detach()
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        top_k: int = 64,
        capture_hidden: bool = True,
        capture_per_head_attn: bool = True,
        device: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.capture_hidden = capture_hidden
        self.capture_per_head_attn = capture_per_head_attn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._hooks: list[Any] = []
        self._layers: list[nn.Module] = []
        self._lock = threading.Lock()

        # Per-step accumulation buffers (reset each token)
        self._step_data: dict[int, LayerSnapshot] = {}
        self._step_start_ns: int = 0

        # Generation state
        self._current_step: int = 0
        self._snapshots: list[ActivationSnapshot] = []

    # ── Hook attachment ───────────────────────────────────────────────────────

    def attach(self):
        """Register all forward hooks. Call once after model is loaded."""
        self._layers = _find_transformer_layers(self.model)
        self._hooks.clear()

        for idx, layer in enumerate(self._layers):
            # Hook the full layer (for timing + hidden state)
            h = layer.register_forward_hook(self._make_layer_hook(idx))
            self._hooks.append(h)

            # Hook the attention sub-module
            attn = _find_attn_module(layer)
            if attn is not None:
                h = attn.register_forward_hook(self._make_attn_hook(idx))
                self._hooks.append(h)

            # Hook the MLP sub-module
            mlp = _find_mlp_module(layer)
            if mlp is not None:
                h = mlp.register_forward_hook(self._make_mlp_hook(idx))
                self._hooks.append(h)

        print(f"[CaptureEngine] Attached {len(self._hooks)} hooks "
              f"across {len(self._layers)} layers.")

    def detach(self):
        """Remove all hooks. Always call this when done."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        print("[CaptureEngine] All hooks detached.")

    # ── Hook factories ────────────────────────────────────────────────────────

    def _make_layer_hook(self, idx: int) -> Callable:
        def hook(module, input, output):
            t_start = time.perf_counter_ns()
            snap = self._get_or_create_layer(idx)

            # Hidden state: first tensor in output (could be tuple)
            out_tensor = output[0] if isinstance(output, tuple) else output
            if self.capture_hidden and out_tensor is not None:
                # Take last token's hidden state, detach to CPU
                hs = out_tensor[0, -1, :].detach().float().cpu().numpy()
                snap.hidden_state = hs

            snap.total_time_ms = (time.perf_counter_ns() - t_start) / 1e6
        return hook

    def _make_attn_hook(self, idx: int) -> Callable:
        def hook(module, input, output):
            t_start = time.perf_counter_ns()
            snap = self._get_or_create_layer(idx)

            # HF attention returns (hidden, attn_weights, ...) or just hidden
            # attn_weights shape: (batch, heads, seq, seq)
            attn_weights = None
            if isinstance(output, tuple) and len(output) > 1:
                attn_weights = output[1]

            if attn_weights is not None and attn_weights is not False:
                try:
                    w = attn_weights[0].detach().float().cpu()  # (H, T, T)
                    # Last token's attention over all previous tokens
                    last_token_attn = w[:, -1, :]               # (H, T)

                    snap.attn_weights_mean = (
                        last_token_attn.mean(dim=0).numpy()     # (T,)
                    )
                    if self.capture_per_head_attn:
                        snap.attn_weights_per_head = (
                            last_token_attn.numpy()             # (H, T)
                        )
                except Exception:
                    pass  # Some models don't expose attn weights

            snap.attn_time_ms = (time.perf_counter_ns() - t_start) / 1e6
        return hook

    def _make_mlp_hook(self, idx: int) -> Callable:
        def hook(module, input, output):
            t_start = time.perf_counter_ns()
            snap = self._get_or_create_layer(idx)

            out_tensor = output[0] if isinstance(output, tuple) else output
            if out_tensor is not None:
                # Last token's MLP output: (hidden_size,)
                acts = out_tensor[0, -1, :].detach().float().cpu().numpy()
                snap.mlp_activations = acts

                # Top-K by absolute magnitude
                k = min(self.top_k, len(acts))
                top_idx = np.argpartition(np.abs(acts), -k)[-k:]
                top_idx = top_idx[np.argsort(np.abs(acts[top_idx]))[::-1]]
                snap.mlp_top_k_indices = top_idx.astype(np.int32)
                snap.mlp_top_k_values = acts[top_idx].astype(np.float32)

            snap.mlp_time_ms = (time.perf_counter_ns() - t_start) / 1e6
        return hook

    # ── Helper ────────────────────────────────────────────────────────────────

    def _get_or_create_layer(self, idx: int) -> LayerSnapshot:
        with self._lock:
            if idx not in self._step_data:
                self._step_data[idx] = LayerSnapshot(layer_idx=idx)
            return self._step_data[idx]

    def _reset_step(self):
        self._step_data = {}
        self._step_start_ns = time.perf_counter_ns()

    def _collect_snapshot(
        self,
        step: int,
        token_id: int,
        input_ids: list[int],
        logits: Optional[torch.Tensor],
    ) -> ActivationSnapshot:
        """Assemble a full ActivationSnapshot from accumulated hook data."""
        step_ms = (time.perf_counter_ns() - self._step_start_ns) / 1e6

        token_str = self.tokenizer.decode(
            [token_id], skip_special_tokens=False
        )

        snap = ActivationSnapshot(
            step=step,
            token_id=token_id,
            token_str=token_str,
            input_token_ids=input_ids,
            step_time_ms=step_ms,
        )

        # Ordered layer snapshots
        for i in range(len(self._layers)):
            snap.layers.append(
                self._step_data.get(i, LayerSnapshot(layer_idx=i))
            )

        # Top-5 logits for next token prediction
        if logits is not None:
            try:
                probs = torch.softmax(logits[0, -1, :], dim=-1)
                top5 = torch.topk(probs, k=5)
                snap.top_logits = [
                    (
                        self.tokenizer.decode([tid.item()]),
                        round(float(prob.item()), 4),
                    )
                    for tid, prob in zip(top5.indices, top5.values)
                ]
            except Exception:
                pass

        # Logit lens: decode each layer's hidden state to vocab prediction
        if self.capture_hidden:
            try:
                lm_head = getattr(self.model, "lm_head", None)
                if lm_head is not None:
                    for layer_snap in snap.layers:
                        if layer_snap.hidden_state is not None:
                            hs_t = torch.tensor(
                                layer_snap.hidden_state,
                                dtype=torch.float32,
                            ).unsqueeze(0).to(self.device)
                            with torch.no_grad():
                                logit_vec = lm_head(hs_t)[0]
                            top_id = int(logit_vec.argmax().item())
                            top_prob = float(
                                torch.softmax(logit_vec, dim=-1)[top_id].item()
                            )
                            top_tok = self.tokenizer.decode([top_id])
                            snap.logit_lens.append(
                                (layer_snap.layer_idx, top_tok, round(top_prob, 4))
                            )
            except Exception:
                pass

        return snap

    # ── Generation loop ───────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        """
        Generator that yields one ActivationSnapshot per output token.
        Runs greedy / sampled generation manually so we can intercept
        each step.

        Usage:
            for snapshot in engine.generate("Hello, world!"):
                process(snapshot)
        """
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        generated_ids = input_ids.clone()

        self._current_step = 0
        past_key_values = None

        with torch.no_grad():
            for step in range(max_new_tokens):
                self._reset_step()

                # Forward pass — hooks fire here
                outputs = self.model(
                    input_ids=generated_ids if step == 0 else new_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                    output_attentions=True,   # expose attention weights
                    return_dict=True,
                )

                past_key_values = outputs.past_key_values
                logits = outputs.logits

                # Sample next token
                if temperature > 0:
                    scaled = logits[:, -1, :] / temperature
                    probs = torch.softmax(scaled, dim=-1)
                    if top_p < 1.0:
                        probs = _top_p_filter(probs, top_p)
                    new_token_id = int(
                        torch.multinomial(probs, num_samples=1).item()
                    )
                else:
                    new_token_id = int(logits[:, -1, :].argmax(dim=-1).item())

                new_token = torch.tensor([[new_token_id]], device=self.device)
                generated_ids = torch.cat([generated_ids, new_token], dim=-1)

                # Assemble and yield snapshot
                snapshot = self._collect_snapshot(
                    step=step,
                    token_id=new_token_id,
                    input_ids=generated_ids[0].tolist(),
                    logits=logits,
                )
                self._current_step += 1
                yield snapshot

                # Stop on EOS
                if new_token_id == self.tokenizer.eos_token_id:
                    break


# ─────────────────────────────────────────────────────────────────────────────
# Utility: top-p nucleus sampling filter
# ─────────────────────────────────────────────────────────────────────────────

def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    # Remove tokens with cumulative prob above the threshold
    sorted_remove = cumulative - sorted_probs > top_p
    sorted_probs[sorted_remove] = 0.0
    probs.scatter_(1, sorted_idx, sorted_probs)
    probs /= probs.sum(dim=-1, keepdim=True)
    return probs
