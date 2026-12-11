"""Frozen single forced inverse read kernel for a trusted upstream producer.
The replay ports consume its two logit values. The package never invokes this kernel.
"""
import math
from residual_assembly.policies.livecode_source import need

LAYERS = (15, 23)

def read_logits(model, ids, spans, label_ids, strength):
    import torch
    need(strength in (0.0, 6.0) and label_ids == [357, 417], "registered inverse read")
    calls = []
    def route(module, args, kwargs):
        mask = kwargs['attention_mask'].clone()
        for query, key in [('read1','producer'),('read2','consumer')]:
            i = spans[query][1]-1
            a,b = spans[key]
            need(b<=i and mask.shape[-2:]==(ids.size(1),ids.size(1)), 'causal source pointer')
            mask[:,:,i,a:b] += strength
        calls.append(module.layer_idx)
        return args, dict(kwargs, attention_mask=mask)
    handles = [model.model.layers[i].self_attn.register_forward_pre_hook(route,with_kwargs=True) for i in LAYERS]
    try:
        with torch.inference_mode():
            logits = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1,label_ids].float().tolist()
    finally:
        for handle in handles:
            handle.remove()
    need(calls==list(LAYERS) and all(math.isfinite(x) for x in logits), 'paired model read')
    return logits
