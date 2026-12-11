from time import monotonic
from residual_assembly.policies.livecode_source import digest, need, OPEN
EOS = {248044, 248046}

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

def writer(engine, ids, ranges, cap):
    import torch
    from .addressed_attention import prefer_passages
    begin = monotonic()
    model = FirstDecision(engine.model,len(ids),ranges,prefer_passages)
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
