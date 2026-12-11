"""Public-prompt retrieval followed by a two-address residual read."""
import math
import re
from collections import Counter

MARKER = "\n\nAnswer the question based on the given documents."
HEADER = re.compile(r"(?:^|\n\n)Document (\d+):\n")
STOP = set("a an the as is was are were it of in on at to from for and or by with this that which what who whose whom when where how did does do be been has have had".split())

def words(s):
    return [w for w in re.findall(r"[^\W_]+",s.casefold()) if w not in STOP]

def retrieve(prompt):
    if MARKER not in prompt or "\nQuestion:" not in prompt:
        return None
    context, tail = prompt.rsplit(MARKER,1)
    heads = list(HEADER.finditer(context))
    if len(heads)<2:
        return None
    question = tail.rsplit("\nQuestion:",1)[1]
    docs = [context[h.end():heads[n+1].start() if n+1<len(heads) else len(context)].strip()
            for n,h in enumerate(heads)]
    names = [d.partition("\n")[0] if "\n" in d and len(d.partition("\n")[0])<=160 else "" for d in docs]
    bags = [Counter(words(doc)) for doc in docs]
    df = Counter(w for b in bags for w in b)
    idf = {w:math.log(1+(len(docs)-v+.5)/(v+.5)) for w,v in df.items()}
    avg = sum(map(lambda b:sum(b.values()),bags))/len(bags)
    query = set(words(question))
    q_phrase = " "+" ".join(words(question))+" "
    score = []
    for name, bag in zip(names,bags):
        size = sum(bag.values())/max(avg,1)
        lexical = sum(idf[w]*bag[w]*2.2/(bag[w]+1.2*(.25+.75*size)) for w in sorted(query & bag.keys()))
        title = words(name)
        if title and " "+" ".join(title)+" " in q_phrase:
            lexical += sum(idf.get(w,0) for w in title)
        score.append(lexical)
    direct = sorted(range(len(docs)),key=lambda j:(-score[j],j))
    combined = score.copy()
    # A title mentioned by a high-ranked source becomes a second-hop candidate.
    for rank,anchor in enumerate(direct[:4]):
        source = " "+" ".join(words(docs[anchor]))+" "
        for j,name in enumerate(names):
            title = words(re.sub(r"\s*\([^()]*\)$","",name))
            if anchor==j or not title or " "+" ".join(title)+" " not in source:
                continue
            strength = min(1,sum(idf.get(w,0) for w in title)/6)
            combined[j] = max(combined[j],score[j]+strength*score[anchor]/(1.3+rank*.5))
    order = sorted(range(len(docs)),key=lambda j:(-combined[j],j))[:8]
    text = context[:heads[0].start()].rstrip()
    spans=[]
    for j in order:
        text += f"\n\nDocument {heads[j][1]}:\n"
        spans.append((len(text),len(text)+len(docs[j])))
        text += docs[j]
    return text+MARKER+tail, spans[:2], [int(heads[j][1]) for j in order]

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
