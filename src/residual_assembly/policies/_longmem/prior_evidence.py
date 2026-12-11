"""Frozen positive-overlap ranking over dated user sentence pairs."""
from collections import Counter
import json
import re

trigger = re.compile(r"\b(previous(?:ly)?|original(?:ly)?|former(?:ly)?|used to|pre[- ]approved|before)\b", re.I)
exclude = re.compile(r"\b(how (?:many|long)|days? between|which came first|who .+ first)\b",re.I)
def words(s):
    return set(re.findall(r"[\w'-]{3,}",s.casefold())) - {"the","did","was","what","have","and","for","before","that","had","when","from","you","can","who","how","are","were"}
def packet(prompt):
    q = prompt.rsplit("\nQuestion: ",1)[1].rsplit("\nAnswer:",1)[0].strip()
    if not trigger.search(q) or exclude.search(q):
        return
    query = words(q)
    candidates = []
    history = prompt.rsplit("\nCurrent Date:",1)[0]
    for block in re.split(r"(?m)^### Session \d+:\s*\n",history)[1:]:
        stamp = re.search(r"Session Date:\s*([^\n]+)",block)[1].strip()
        turns = json.JSONDecoder().raw_decode(block.split("Session Content:",1)[1].lstrip())[0]
        for t in turns:
            if t["role"]!="user":
                continue
            sentences=re.split(r"(?<=[.!?])\s+",t["content"])
            for i in range(0,len(sentences),2):
                s=" ".join(sentences[i:i+2]).strip()
                if s and len(s)<=1400:
                    candidates.append((stamp,s))
    bags=[words(s) for _,s in candidates]
    freq=Counter(w for b in bags for w in b)
    def relevance(i):
        return sum(1/freq[w] for w in sorted(query & bags[i]))
    ranked=[i for i in sorted(range(len(bags)),key=lambda i:(-relevance(i),i)) if relevance(i)>0][:8]
    if len(ranked)<2:
        return
    notes={chr(65+n):f"Session {candidates[j][0]}. User: {candidates[j][1]}" for n,j in enumerate(sorted(ranked))}
    return dict(question=q,notes=notes)
