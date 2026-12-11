from functools import partial
from time import monotonic
import math
from .common import EOS, digest, need
from .mechanism import OPEN

class FirstDecision:
    def __init__(self, model, total, ranges, prefer_passages):
        self.model, self.config = model, model.config
        self.total,self.ranges,self.prefer = total,ranges,prefer_passages
        self.seen = self.fires = 0
    def __call__(self,input_ids,past_key_values=None,**kwargs):
        self.seen += input_ids.size(1)
        if self.seen == self.total:
            if input_ids.size(1)>1:
                out=self.model(input_ids=input_ids[:,:-1],past_key_values=past_key_values,**kwargs)
                past_key_values=out.past_key_values
            with self.prefer(self.model,self.ranges,self.total):
                out=self.model(input_ids=input_ids[:,-1:],past_key_values=past_key_values,**kwargs)
            self.fires+=1
            return out
        return self.model(input_ids=input_ids,past_key_values=past_key_values,**kwargs)

def writer(engine, ids, ranges, cap, multiplier=4):
    import torch
    from .addressed_attention import prefer_passages
    begin = monotonic()
    model = FirstDecision(engine.model,len(ids),ranges,partial(prefer_passages, multiplier=multiplier))
    data = torch.tensor([ids],device=engine.device)
    cache = None
    for chunk in data.split(1024,dim=1):
        out = model(input_ids=chunk,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache = out.past_key_values
    trace = []
    for step in range(cap):
        value = int(out.logits[0,-1].argmax())
        trace.append(value)
        if value in EOS or step+1 == cap:
            break
        out = model(input_ids=data.new_tensor([[value]]),past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache = out.past_key_values
    need(model.fires == 1,"historical first-decision intervention missing")
    actual = data[0].tolist()
    a,b = ranges[1]
    return dict(input_tokens=len(actual), input_ids_sha256=digest(actual), draft_context_tokens=len(actual[a:b]),
                draft_ids_sha256=digest(actual[a:b]), token_ids=trace, prediction=OPEN+engine.tok.decode(trace,skip_special_tokens=True),
                fires=model.fires, elapsed_seconds=monotonic()-begin)


def validate_writer(obj, tok, cap):
    t = obj["token_ids"]
    need(type(t) == list and 0 < len(t) <= cap and all(type(i) is int and 0 <= i < len(tok) for i in t)
         and not EOS.intersection(t[:-1]) and (t[-1] in EOS or len(t) == cap), "writer termination")
    need(obj["fires"] == 1 and obj["prediction"] == OPEN+tok.decode(t,skip_special_tokens=True) and
         math.isfinite(obj["elapsed_seconds"]) and obj["elapsed_seconds"] > 0, "writer decode")


