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
