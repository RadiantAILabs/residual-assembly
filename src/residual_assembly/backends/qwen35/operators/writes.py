"""Shared scalar gains on native contextual reads and their Qwen output gates."""
import json
from pathlib import Path

import torch

from .addressing import joint_read


class GatedWriter(torch.nn.Module):
    """Store a read gain and gate offset per query head at each of two blocks."""

    sites = (27, 31)

    def __init__(self, parameters):
        super().__init__()
        values = torch.as_tensor(parameters, dtype=torch.float32)
        if values.shape != (2, 2, 16) or not values.isfinite().all() or values.abs().max() > 5:
            raise ValueError("Expected a bounded 2-layer by 2-control by 16-head bank")
        self.controls = torch.nn.Parameter(values.clone())

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["controls"])

    def gates(self, engine, hooks, lanes):
        """Attach gate-offset hooks to the selected lanes for the lifetime of the hook stack."""
        for site_index, layer in enumerate(self.sites):
            attn = engine.body.layers[layer].self_attn

            def change(module, args, packed, index=site_index):
                # Qwen packs the query and its pre-sigmoid gate into adjacent slices per head.
                original = packed[lanes, -1].reshape(-1, 16, 2, packed.shape[-1] // 32)
                shifted = original.clone()
                shifted[:, :, 1] = (original[:, :, 1].float() + self.controls[index, 1, :, None]).to(packed.dtype)
                out = packed.clone()
                out[lanes, -1] = shifted.flatten(1)
                return out

            hooks.callback(attn.q_proj.register_forward_hook(change).remove)

    def mix(self, layer, mixture, values, source, groups):
        gains = self.controls[self.sites.index(layer), 0]
        return joint_read(mixture, values, source, gains, groups)
