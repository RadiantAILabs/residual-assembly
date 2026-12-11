"""Paired label reads specialized from coding_inverse and coding_index."""
import json
import math
import re
from .common import digest, need, MODEL
from .store import stage, sha_text

TASKS = dict(
    generic='Review the supplied task, program and failure. Select the candidate statement most likely to correct the program.',
    targeted='Use the stated input lengths, the ordering established by the code, and the range represented by the local recurrence. Select the candidate statement whose indices recover the intended boundary on each operand.')
FORMAT = ' Choose one listed digit. Return the digit alone. Choose the unchanged statement if no edit is justified.'


def vector(root, name, req, draw):
    result, receipt = stage(root,name,req,draw)
    scores = result["logits"]
    labels = req["labels"]
    need(len(scores)==len(labels) and all(math.isfinite(x) for x in scores), "finite constrained scores required")
    return dict(logits=scores, labels=labels, input=digest(req["ids"]), tokens=len(req["ids"]),
                request=digest(req),receipt=receipt)

def inverse(root, row, patch, eng):
    import torch
    from upstream.inverse_input import encode
    prompt = re.split(r'(?im)^\s*(?:example\b|sample input\b)',row["prompt"],maxsplit=1)[0].strip()[:1200]
    plan = encode(eng.tok,dict(prompt=prompt,proposal=patch))
    ids = torch.tensor([plan["ids"]])
    model = eng.model
    spans = plan["spans"]
    outputs = {}
    need(plan["choices"]==[357,417], "inverse label ABI")
    model.set_attn_implementation("eager")
    try:
        need(model.config._attn_implementation=="eager","dense eager inverse read required")
        for arm, strength in (("generic",0.0),("addressed",6.0)):
            req = dict(runtime=dict(eng.runtime,attention="eager"),case=digest(row),op="inverse",ids=plan["ids"],
                       labels=plan["choices"],spans=spans,layers=[15,23],bias=strength,arm=arm)
            def draw():
                calls = []
                def route(module, args, kwargs):
                    mask = kwargs["attention_mask"].clone()
                    for query,key in (("read1","producer"),("read2","consumer")):
                        i = spans[query][1]-1
                        a,b = spans[key]
                        need(b<=i and mask.shape[-2:]==(ids.size(1),ids.size(1)), "inverse causal coordinates")
                        mask[:,:,i,a:b] += strength
                    calls.append(module.layer_idx)
                    return args, dict(kwargs, attention_mask=mask)
                handles = [model.model.layers[i].self_attn.register_forward_pre_hook(route,with_kwargs=True)
                           for i in (15,23)]
                try:
                    out = model(input_ids=ids,use_cache=False,logits_to_keep=1)
                    logits = out.logits[0,-1,plan["choices"]].float().tolist()
                finally:
                    for handle in handles:
                        handle.remove()
                need(calls==[15,23], "inverse hook count")
                return dict(logits=logits,layers=calls)
            outputs[arm] = vector(root,"inverse-"+arm,req,draw)
    finally:
        model.set_attn_implementation("sdpa")
    return outputs

def menu(root, row, raw_code, ex, location, options, eng):
    import torch
    data = dict(publisher_premise=row["prompt"].split("Sample Input")[0], program=raw_code,
                public_input=ex["input"], expected=ex["output"], observed=None, exception="IndexError",
                location=location, choices={o["label"]:o["statement"] for o in options})
    labels = [eng.tok.encode(o["label"],add_special_tokens=False) for o in options]
    need(labels==[[i] for i in range(15,15+len(options))], "menu label ABI")
    output = {}
    for arm in ("generic","targeted"):
        msg = [dict(role="system",content=TASKS[arm]+FORMAT),dict(role="user",content=json.dumps(data,ensure_ascii=False))]
        prompt = eng.tok.apply_chat_template(msg,enable_thinking=False,tokenize=False,add_generation_prompt=True)
        ids = eng.tok.encode(prompt,add_special_tokens=False)
        need(len(ids)<8192,"menu token budget")
        req = dict(runtime=eng.runtime,case=digest(row),op="menu",ids=ids,labels=[x[0] for x in labels],arm=arm,
                   prompt_sha256=sha_text(prompt),chunk=256)
        def draw():
            cache = None
            for chunk in torch.tensor([ids]).split(256,dim=1):
                out = eng.model(input_ids=chunk,past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache = out.past_key_values
            return dict(logits=out.logits[0,-1].float()[req["labels"]].tolist())
        output[arm] = vector(root,"menu-"+arm,req,draw)
    return output
