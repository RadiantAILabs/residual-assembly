"""One observed late query on teacher-forced native IDs and a fixed relation cue."""
from time import monotonic
from unittest.mock import patch

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import ALL_ATTENTION_FUNCTIONS
from .common import digest
from .mechanism import CUE, WIDTH, choose, encode
from .render import render
from .common import CUT, need


def attention_masses(query, key, mask, scale, starts, offset):
    # Grouped query heads share each K head. All keys, including the prompt and cue,
    # stay in the softmax denominator. No full square attention matrix is formed.
    b, h, n, d = query.shape
    k = key.shape[1]
    need(b == n == 1 and h % k == 0 and key.shape[0] == 1, "single grouped Qwen read")
    q = query[0, :, 0].float().reshape(k, h//k, d)
    logits = torch.einsum("kgd,ktd->kgt", q, key[0].float()).reshape(1, h, 1, -1) * scale
    if mask is not None:
        need(mask.shape[-2:] == (1, key.shape[-2]), "unexpected single-query mask")
        logits = logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask.float()
    prob = logits.softmax(-1).mean(dim=1).flatten()
    need(bool(torch.isfinite(prob).all()) and abs(prob.sum().item()-1) < 1e-5, "invalid attention")
    return [prob[offset+s:offset+s+WIDTH].sum().item() for s in starts]


@torch.inference_mode()
def rank(engine, row, prefix, starts):
    start = monotonic()
    prompt, thinking = render(engine.tok, row, "posttrained")
    ids = encode(engine.tok, prompt)
    cue = encode(engine.tok, CUE)
    sequence = ids + prefix + cue
    need(thinking and len(prefix) == CUT and cue, "rank source")
    need(len(sequence) <= engine.model.config.max_position_embeddings, "rank context limit")
    data = torch.tensor([sequence], device=engine.device)
    cache = None
    for block in data[:, :-1].split(1024, dim=1):
        out = engine.model(input_ids=block, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    target = engine.model.model.layers[27].self_attn
    original = ALL_ATTENTION_FUNCTIONS.get_interface
    observations = []

    def observed_interface(name, default):
        original_forward = original(name, default)
        def forward(module, query, key, value, attention_mask, **kwargs):
            if module is target:
                need(name == "sdpa" and key.shape[-2] == len(sequence) and kwargs["dropout"] == 0,
                     "unverified attention read")
                observations.append(attention_masses(query, key, attention_mask, kwargs["scaling"], starts, len(ids)))
            return original_forward(module, query, key, value, attention_mask, **kwargs)
        return forward

    with patch.object(ALL_ATTENTION_FUNCTIONS, "get_interface", observed_interface):
        engine.model(input_ids=data[:, -1:], past_key_values=cache, use_cache=True, logits_to_keep=1)
    (masses,) = observations
    return dict(origin_input_sha256=digest(ids), rank_input_sha256=digest(sequence), prefix_ids=CUT,
                prompt_tokens=len(ids), cue_ids=cue, input_tokens=len(sequence), block=27, query_reads=1,
                starts=starts, masses=masses, selected=choose(starts, masses), seconds=monotonic()-start)
