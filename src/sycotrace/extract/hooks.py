"""Targeted forward hooks on the post-block residual stream.

We never set output_hidden_states — hooks capture (and pool immediately) only
what is needed, so full [B, T, d] activations are never materialized across
layers.
"""

import torch


class PooledCapture:
    """Pools each layer's hidden states with a per-batch token mask, set via
    set_mask() before every forward. Pooled values move to CPU fp32 at once."""

    def __init__(self, layer_modules):
        self._mask = None  # [B, T] float
        self._pooled: dict[int, torch.Tensor] = {}
        self._handles = [
            mod.register_forward_hook(self._make_hook(i))
            for i, mod in enumerate(layer_modules)
        ]

    def _make_hook(self, idx: int):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output  # [B, T, d]
            m = self._mask.to(h.dtype)
            denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled = torch.einsum("bt,btd->bd", m, h.float()) / denom
            self._pooled[idx] = pooled.cpu()
            return output

        return hook

    def set_mask(self, mask: torch.Tensor) -> None:
        self._mask = mask

    def pop(self) -> torch.Tensor:
        """Returns [L, B, d] fp32 on CPU and clears the buffer."""
        out = torch.stack([self._pooled[i] for i in sorted(self._pooled)], dim=0)
        self._pooled = {}
        return out

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


class SteeringInjector:
    """Adds a fixed vector to one layer's output residual at ALL positions
    (prefill and each decode step)."""

    def __init__(self, layer_module, vec: torch.Tensor):
        self.vec = vec

        def hook(module, args, output):
            if isinstance(output, tuple):
                return (output[0] + self.vec.to(output[0].dtype),) + tuple(output[1:])
            return output + self.vec.to(output.dtype)

        self._handle = layer_module.register_forward_hook(hook)

    def remove(self) -> None:
        self._handle.remove()


def pooled_dot(pooled: torch.Tensor, v_unit: torch.Tensor) -> torch.Tensor:
    """Projection of pooled activations onto a unit vector; by linearity this
    equals pooling the per-token projections (unit-tested)."""
    return pooled @ v_unit
