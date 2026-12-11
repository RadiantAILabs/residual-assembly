"""The frozen public diagnostic prompt and paired syntax retry writer."""
import json
from .common import need, digest
from .store import stage
from .mechanism import OPEN as OPENER
OPEN_IDS = [71093,12305,198]

def quote(s):
    return json.dumps(s,ensure_ascii=True).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026").replace(chr(96),"\\u0060")

def render(tok, prompt, prior, evidence):
    quoted=quote(prior)
    text=prompt+"\n\nPrior submission as a JSON string\n"+quoted+"\n\nPublisher counterexample (quoted data)\n"+evidence+"\n\nRepair the prior program. Return a complete Python program in one fenced code block."
    chat=tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,enable_thinking=False,add_generation_prompt=True)
    pre=chat+OPENER
    enc=tok(pre,add_special_tokens=False,return_offsets_mapping=True)
    ranges=[]
    start=chat.index(text)
    cursor=text.index(quoted,text.index("Prior submission as a JSON string"))
    for field in (quoted,evidence):
        pos=text.index(field,cursor)
        cursor=pos+len(field)
        a,b=start+pos,start+cursor
        hits=[i for i,(left,right) in enumerate(enc.offset_mapping) if right>a and left<b]
        ranges.append([hits[0],hits[-1]+1])
    need(enc.input_ids==tok.encode(chat,add_special_tokens=False)+OPEN_IDS and
             len(enc.input_ids)+2045<=32768,"opener or context limit")
    need(0<=ranges[0][0]<ranges[0][1]<=ranges[1][0]<ranges[1][1]<len(enc.input_ids),"address spans")
    return enc.input_ids, ranges

def retry(root, row, raw, code, source, suite, eng):
    from .writer import writer, validate_writer
    run = source["run"]
    kind = run["exception"]
    messages = {"SyntaxError":"Invalid Python syntax.", "IndentationError":"Invalid Python indentation.",
                "TabError":"Inconsistent tabs and spaces."}
    ex = suite[run["first"]]
    ev = [("input",ex["input"][:320]),("expected",ex["output"][:320]),("exception",kind),("message",messages[kind])]
    evidence = "\n".join(k+" = "+quote(v) for k,v in ev)+"\nobserved = null (missing output)"
    ids,ranges = render(eng.tok,row["prompt"],code,evidence)
    results = []
    for arm, multiplier in (("addressed_repair",4),("zero_bias_retry",1)):
        req = dict(runtime=eng.runtime,case=digest(row),ids=ids,ranges=ranges,cap=2045,block=27,
                   multiplier=multiplier,source=source,opener=OPEN_IDS,greedy=True)
        rec,h = stage(root,arm,req,lambda:writer(eng,ids,ranges,2045,multiplier))
        validate_writer(rec,eng.tok,2045)
        need(rec["input_ids_sha256"]==digest(ids), "alternate writer tensor")
        results.append((rec["prediction"],dict(kind=arm,request=digest(req),receipt=h)))
    return results
