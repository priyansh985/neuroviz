"""
Activation Steering
===================
Allows the frontend to inject modifications to specific neuron activations
during generation. The user picks a layer + neuron index + delta value,
and the next forward pass will add that delta to the neuron's output.

This is done via a "steering hook" that wraps the normal MLP hook.
Multiple steers can be active simultaneously.

API:
  POST /steer         { layer_idx, neuron_idx, delta, mode }
  DELETE /steer       { layer_idx, neuron_idx }   — remove one steer
  DELETE /steer/all   — clear all steers
  GET  /steer         — list active steers
"""

from dataclasses import dataclass, field
from typing import Literal
import torch
import torch.nn as nn


@dataclass
class SteerDirective:
    layer_idx: int
    neuron_idx: int
    delta: float           # value to add to neuron activation
    mode: Literal["add", "set", "scale"] = "add"


class SteeringEngine:
    """
    Maintains a set of active SteerDirectives and applies them
    during each forward pass by injecting into the MLP output tensor.

    Works alongside CaptureEngine — steering hooks fire after capture hooks.
    """

    def __init__(self):
        self._directives: dict[tuple[int, int], SteerDirective] = {}
        self._hooks: list = []

    @property
    def directives(self) -> list[SteerDirective]:
        return list(self._directives.values())

    def add(self, d: SteerDirective):
        self._directives[(d.layer_idx, d.neuron_idx)] = d

    def remove(self, layer_idx: int, neuron_idx: int):
        self._directives.pop((layer_idx, neuron_idx), None)

    def clear(self):
        self._directives.clear()

    def attach(self, layers: list[nn.Module]):
        """Attach steering hooks to each transformer layer's MLP."""
        self.detach()
        for idx, layer in enumerate(layers):
            mlp = self._find_mlp(layer)
            if mlp is None:
                continue
            h = mlp.register_forward_hook(self._make_steer_hook(idx))
            self._hooks.append(h)

    def detach(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _find_mlp(self, layer: nn.Module):
        for name in ("mlp", "feed_forward", "ffn", "feedforward"):
            if hasattr(layer, name):
                return getattr(layer, name)
        return None

    def _make_steer_hook(self, layer_idx: int):
        def hook(module, input, output):
            # Collect all directives for this layer
            layer_dirs = [
                d for (li, _), d in self._directives.items()
                if li == layer_idx
            ]
            if not layer_dirs:
                return output

            out = output[0] if isinstance(output, tuple) else output
            modified = out.clone()

            for d in layer_dirs:
                ni = d.neuron_idx
                if ni >= modified.shape[-1]:
                    continue
                if d.mode == "add":
                    modified[..., ni] += d.delta
                elif d.mode == "set":
                    modified[..., ni] = d.delta
                elif d.mode == "scale":
                    modified[..., ni] *= d.delta

            if isinstance(output, tuple):
                return (modified,) + output[1:]
            return modified

        return hook
