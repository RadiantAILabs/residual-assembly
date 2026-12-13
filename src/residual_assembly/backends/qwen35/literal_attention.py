"""Instance-scoped fitted attention for the single-list CPU BF16 literal binding."""

from contextlib import ExitStack, contextmanager
from copy import copy
from unittest.mock import patch

import torch
from transformers import AttentionInterface
from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward


def _fitted_attention(module, q, k, values, *args, literal_mix, **kwargs):
    mixture, weights = eager_attention_forward(module, q, k, values, *args, **kwargs)
    return literal_mix(module, mixture, values), weights


# A stateless named backend. Only modules with this explicit config select it.
_IMPLEMENTATION = "residual_assembly.literal_writer_v1"
AttentionInterface.register(_IMPLEMENTATION, _fitted_attention)


@contextmanager
def addressed(engine, writer, position, *, observations=None):
    """Select the fitted read on this engine's two attention modules for one decision."""
    source = torch.tensor([position])
    visited = []

    def mix(module, mixture, values):
        layer = module.layer_idx
        changed = mixture.clone()
        changed[:, -1] = writer.mix(layer, mixture[:, -1], values, source, module.num_key_value_groups)
        if observations is not None:
            observations.append([layer, int(source.item())])
        visited.append(layer)
        return changed

    with ExitStack() as hooks:
        for layer in writer.sites:
            attn = engine.body.layers[layer].self_attn
            # Qwen normally shares the same config across every layer of a model.
            config = copy(attn.config)
            config._attn_implementation = _IMPLEMENTATION
            hooks.enter_context(patch.object(attn, "config", config))
        writer.gates(engine, hooks, slice(None))
        yield {"literal_mix": mix}
    if tuple(visited) != writer.sites:
        raise RuntimeError("Qwen did not execute the two fitted attention reads")
