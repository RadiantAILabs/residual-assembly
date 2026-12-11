"""Decode public question structure and rank LongBench evidence windows."""
import math
import re
from collections import Counter

def parse(name,prompt):
    context=""
    if name=="longbench2":
        text,tail=prompt.rsplit("\n</text>\n",1)
        context=text.split("<text>\n",1)[1]
        question,opts=tail.split("\nChoices:\n",1)
        question=question.removeprefix("\nWhat is the correct answer to this question: ")
        opts=opts.rsplit("\n\nLet's think step by step.",1)[0]
        pattern=r"(?m)^\(([A-J])\) "
    else:
        sep=":" if name=="gpqa_diamond" else r"\)"
        pattern=r"(?m)^([A-J])"+sep+" "
        rest=prompt.split("\n\n",1)[1]
        starts=list(re.finditer(r"(?m)^A"+sep+" ",rest))
        if not starts:
            return None
        pos=starts[-1].start()
        question,opts=rest[:pos],rest[pos:]
    matches=list(re.finditer(pattern,opts))
    if len(matches)<2 or [m[1] for m in matches]!=list("ABCDEFGHIJ"[:len(matches)]):
        return None
    choices=[opts[m.end():matches[j+1].start() if j+1<len(matches) else len(opts)].strip() for j,m in enumerate(matches)]
    positional=r"\b(?:all|none|both|either|any) of (?:the )?(?:above|below|these|those)|\b(?:option|choice|answers?)\s+[A-J]\b|\b[A-J]\s+(?:and|or)\s+[A-J]\b"
    if any(re.search(positional,c,re.I) for c in choices) or not all(choices):
        return None
    return question.strip(),choices,context

def support(context,q,choices,tok):
    if not context:
        return ""
    ids=tok.encode(context,add_special_tokens=False)
    if len(ids)<=5000:
        return context
    chunks=[tok.decode(ids[j:j+256]) for j in range(0,len(ids),256)]
    words=lambda s:set(w for w in re.findall(r"\w+",s.casefold()) if len(w)>2)
    sets=[words(s) for s in chunks]
    qset=words(q)
    option=set().union(*(words(c) for c in choices))
    df=Counter(w for s in sets for w in s)
    def relevance(j):
        return sum((1 if w in qset else .4)*math.log((len(sets)+1)/(df[w]+.5))
                   for w in sorted(sets[j] & (qset|option)))
    chosen=sorted(sorted(range(len(chunks)),key=lambda j:(-relevance(j),j))[:16])
    return "\n[...]\n".join(chunks[j] for j in chosen)
