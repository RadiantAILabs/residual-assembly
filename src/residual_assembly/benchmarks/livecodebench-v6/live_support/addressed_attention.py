"""Raise attention to two token ranges for one cached, unpadded Qwen decision."""
from contextlib import contextmanager
from math import log

import torch


@contextmanager
def prefer_passages(model, ranges, key_length, multiplier=4):
    """Apply the enrolled treatment or its zero-bias sham at the same block."""
    if multiplier not in (1, 4):
        raise ValueError("unknown attention multiplier")
    if len(ranges) != 2:
        raise ValueError("the program takes two half-open passage ranges")
    (a, b), (c, d) = sorted(ranges)
    if not (0 <= a < b <= c < d <= key_length - 1):
        raise ValueError("passage ranges must be disjoint and must precede the query")
    module = model.model.layers[27].self_attn
    calls = []
    def route(layer, args, kwargs):
        hidden = kwargs["hidden_states"]
        if hidden.shape[:2] != (1, 1):
            raise ValueError("expected one unpadded cached query")
        cache = kwargs["past_key_values"]
        if int(cache.get_seq_length(layer.layer_idx)) + 1 != key_length:
            raise ValueError("address coordinates differ from the cached sequence")
        mask = kwargs.get("attention_mask")
        bias = hidden.new_zeros((1, 1, 1, key_length), dtype=torch.float32)
        bias[..., a:b] = log(multiplier)
        bias[..., c:d] = log(multiplier)
        if mask is not None:
            if mask.shape[-2:] != (1, key_length):
                raise ValueError("unexpected key or query length in attention mask")
            if mask.dtype == torch.bool:
                bias = bias.masked_fill(~mask, float("-inf"))
            else:
                bias = bias + mask.float()
        calls.append(1)
        return args, {**kwargs, "attention_mask": bias.to(hidden.dtype)}
    handle = module.register_forward_pre_hook(route, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
    if len(calls) != 1:
        raise RuntimeError(f"expected one addressed decision, saw {len(calls)}")
