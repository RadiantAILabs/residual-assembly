"""Observe one eager Qwen query head and address its producer's literal prompt."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch

from .operators.operator_hooks import digest


@dataclass
class AttentionAddress:
    model: object
    origin: dict
    position: int
    weight: float

    def read(self, engine):
        if self.model is not engine.model:
            raise ValueError("Attention address belongs to a different checkpoint")
        token = self.origin["source_ids"][self.position]
        return token, dict(op="prompt_argmax", source_position=self.position, selected_id=token,
                           weight=self.weight, weights_sha256=self.origin["weights_sha256"])


@dataclass
class ResidentAddress:
    model: object
    origin: dict
    row: torch.Tensor
    visible: torch.Tensor
    position: torch.Tensor
    selected: torch.Tensor

    def token_for(self, engine):
        if self.model is not engine.model:
            raise ValueError("Attention address belongs to a different checkpoint")
        return self.selected

    def render_capture(self, prompt_ids, emitted):
        step = self.origin["decision"]
        _trace_row(self.origin, prompt_ids + emitted[:step], self.visible, self.row)
        self.origin["emitted_id"] = emitted[step]
        return self.origin

    def render_read(self):
        return dict(op="prompt_argmax", source_position=int(self.position), selected_id=int(self.selected),
                    weight=float(self.row.index_select(0, self.position)), weights_sha256=self.origin["weights_sha256"])


def _trace_row(origin, source_ids, visible, row):
    origin.update(source_ids=source_ids, prompt_length=len(source_ids) - origin["decision"],
                  masked_positions=(~visible).nonzero().flatten().tolist(), dtype=str(row.dtype),
                  shape=list(row.shape), weights_sha256=digest(row))


def _visible_keys(mask, weights, head):
    if mask is None:
        # This target supplies one unpadded sequence ending at the selected query.
        return torch.ones_like(weights[0, head, -1], dtype=torch.bool)
    if (not isinstance(mask, torch.Tensor) or not mask.is_floating_point() or mask.ndim != 4
            or mask.shape[-1] != weights.shape[-1]):
        raise ValueError("Expected the eager additive sequence mask in producer key coordinates")
    try:
        biases = mask.expand_as(weights)[0, head, -1]
    except RuntimeError as exc:
        raise ValueError("Sequence mask does not cover the selected head and query") from exc
    visible = biases == 0
    blocked = biases.isneginf() | (biases == torch.finfo(biases.dtype).min)
    if not (visible | blocked).all():
        raise ValueError("Unsupported eager sequence mask value")
    return visible


def _observe(module, _args, kwargs, output, *, binding, engine, generation, prompt_size, source_ids, table,
             cached_ids=()):
    name, head, step = binding["name"], binding["head"], binding["decision"]
    if name in table:
        raise ValueError("Attention site executed twice at the declared decision")
    resident = isinstance(source_ids, torch.Tensor)
    key_count = len(source_ids) + len(cached_ids)
    if prompt_size < 1 or key_count != prompt_size + step:
        raise ValueError("Source IDs do not cover the declared producer decision")
    queries = prompt_size if step == 0 else 1
    shape = (1, engine.body.config.num_attention_heads, queries, key_count)
    weights = output[1] if isinstance(output, tuple) and len(output) == 2 else None
    if not isinstance(weights, torch.Tensor) or weights.shape != shape or weights.dtype != torch.bfloat16:
        raise ValueError("Missing or incompatible eager attention weights for the declared head/query/cache")
    if resident and (source_ids.shape != (prompt_size,) or source_ids.dtype != torch.long
                     or source_ids.device != weights.device):
        raise ValueError("Expected the original producer prompt ID tensor on the attention device")
    positions = kwargs.get("position_ids")
    expected = torch.arange(key_count - queries, key_count, device=weights.device)
    if not isinstance(positions, torch.Tensor) or not torch.equal(positions, expected.unsqueeze(0)):
        raise ValueError("Attention query positions differ from the producer sequence")
    if "attention_mask" not in kwargs:
        raise ValueError("Missing Qwen sequence mask argument")
    visible = _visible_keys(kwargs["attention_mask"], weights, head)
    if not visible[:prompt_size].any():
        raise ValueError("All original producer prompt positions are masked")
    row = weights[0, head, -1]
    if not torch.isfinite(row).all() or (row < 0).any() or (row[~visible] != 0).any():
        raise ValueError("Invalid attention probability or nonzero weight at a masked position")
    total = row.float().sum()
    if not resident:
        total = float(total)
    if abs(total - 1) > torch.finfo(row.dtype).eps:
        raise ValueError("Expected a normalized eager attention row")
    # The only bound address operation needs an argmax within the original prompt.
    # Reduce while the real attention tensor is live. argmax returns the first maximum.
    position = row[:prompt_size].masked_fill(~visible[:prompt_size], -1).argmax()
    if not resident:
        position = int(position)
    origin = dict(artifact=name, generation=generation, decision=step, site="attention",
                  block=module.layer_idx, head=head, prediction_position=key_count - 1,
                  model=engine.model.name_or_path, source_space="producer_sequence")
    if resident:
        position = position.reshape(1)
        selected = source_ids.index_select(0, position)
        # Keep just this query row past the forward, independent of the full attention allocation.
        table[name] = ResidentAddress(engine.model, origin, row.detach().clone(), visible, position, selected)
        return
    _trace_row(origin, source_ids, visible, row)
    table[name] = AttentionAddress(engine.model, origin, position, float(row[position]))


@contextmanager
def capture_heads(engine, bindings, generation, prompt, emitted, table):
    """Register read-only hooks on the requested full-attention modules for this decision."""
    if isinstance(prompt, torch.Tensor):
        # Keep the original gather operand. The lane already owns the generated prefix for tracing.
        source_ids, cached_ids = prompt, emitted
    else:
        source_ids, cached_ids = prompt + emitted, ()
    with ExitStack() as hooks:
        for binding in bindings:
            block = binding["block"]
            config = engine.body.config
            if (block >= len(config.layer_types) or block >= len(engine.body.layers)
                    or config.layer_types[block] != "full_attention" or config.num_attention_heads != 16):
                raise ValueError("Incompatible checkpoint full-attention site or query-head count")
            layer = engine.body.layers[block]
            module = getattr(layer, "self_attn", None)
            if (layer.block_type != "full_attention" or module is None or module.layer_idx != block
                    or module.config._attn_implementation != "eager" or module.training):
                raise ValueError("Expected the selected eager Qwen attention module in evaluation mode")
            observe = partial(_observe, binding=binding, engine=engine, generation=generation,
                              prompt_size=len(prompt), source_ids=source_ids, table=table, cached_ids=cached_ids)
            hooks.callback(module.register_forward_hook(observe, with_kwargs=True).remove)
        yield
    if any(binding["name"] not in table for binding in bindings):
        raise ValueError("Qwen did not execute a declared attention capture")
