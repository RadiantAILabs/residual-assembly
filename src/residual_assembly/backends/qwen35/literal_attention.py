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


class SingleHead:
    """Archived L27H1 read and post-gate gain used by the permutation pilot."""
    sites = (27,)

    def gates(self, engine, hooks, lanes):
        attn = engine.body.layers[27].self_attn
        channels = slice(attn.head_dim, 2 * attn.head_dim)

        def amplify(module, args):
            gated = args[0].clone()
            gated[lanes, -1, channels] *= 1.5
            return (gated, *args[1:])

        hooks.callback(attn.o_proj.register_forward_pre_hook(amplify).remove)

    def mix(self, layer, mixture, values, source, groups):
        mixed = mixture.clone()
        lanes = torch.arange(len(source), device=source.device)
        mixed[:, 1] = values[lanes, 1 // groups, source]
        return mixed


@contextmanager
def addressed(engine, writer, position, *, observations=None):
    """Apply the selected writer at its configured attention modules for one decision."""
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
        raise RuntimeError("Qwen did not execute the configured attention reads")
