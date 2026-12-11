"""Generate and retain measured native, historical and middle parent streams."""
from .common import CUT, MODEL, digest, need, replay, settings
from .mechanism import CUE, WIDTH, candidate_layouts, choose, encode, layout, matched_cap
from .render import render
from .store import save, sha_text, stage
from .validation import validate_native, validate_field

def capture(root, row, examples, abi, runtime, predict, write, rank):
    from upstream.project import format_features
    tok = runtime.tok
    uid = row["id"]
    prompt = row["prompt"]
    chat, _ = render(tok, row, "posttrained")
    ids = encode(tok, chat)
    base = dict(model=MODEL, case=digest(row), runtime=runtime.runtime, suite=digest(examples), abi=digest(abi))
    req = dict(base, op="native", input_ids=ids, settings=settings(uid))
    def native_call():
        r = predict(runtime, row)
        return dict(r, index=0, public_sha256=digest(row), model_manifest=MODEL)
    native, receipt = stage(root, "native", req, native_call)
    validate_native(native, row, 0, tok)
    tokens = native["token_ids"]
    prefix = tokens[:CUT]
    audit, draft = replay(tokens, tok)
    partial = tok.decode(prefix, skip_special_tokens=False)
    markers = [partial.count(x) for x in ("</think>", "<|im_end|>", "<|endoftext|>")]
    def summary(ret, rec):
        trace = ret["token_ids"]
        return dict(answer=sha_text(ret["prediction"]), input=ret["input_ids_sha256"], receipt=rec,
                    trace=digest(trace), tokens=len(trace), last=trace[-1])
    n = dict(summary(native, receipt), prefix=audit["prefix_sha256"], prefix_tokens=len(prefix), markers=markers)
    e = dict(version=1, model=MODEL, protocol="enrolled", prompt=sha_text(prompt),
             format=format_features(prompt,uid.split("/")[1]), native=n, history=None, window=None)
    blobs = {n["answer"]:native["prediction"]}
    if draft is not None:
        old = layout(tok, prompt, draft)
        def stream(name, input_ids, spec, cap):
            request = dict(base, op=name, ids=input_ids, ranges=spec.ranges, cap=cap, block=27, multiplier=4,
                           input_tokens=len(input_ids), opener=3, chunk=1024, greedy=True)
            ret, rec = stage(root, name, request, lambda:write(runtime, input_ids, spec.ranges, cap))
            from .writer import validate_writer
            validate_writer(ret,tok,cap)
            a,b = spec.ranges[1]
            need(ret["input_ids_sha256"] == digest(input_ids) and ret["input_tokens"] == len(input_ids)
                 and ret["draft_ids_sha256"] == digest(input_ids[a:b]), "writer input tensor binding")
            proj = dict(summary(ret,rec), block=27, cap=cap, factor=4, fires=ret["fires"])
            blobs[proj["answer"]] = ret["prediction"]
            return ret, proj, request
        h,e["history"],_ = stream("historical", old.ids, old, 2045)
        validate_field(dict(h,index=0,id=uid,arm="code_field",model_manifest=MODEL,ranges=old.ranges,
                            prefix_cost=3),row,0,tok,draft)
        control,pos,starts = candidate_layouts(tok,prompt,prefix)
        cap = matched_cap(tok)
        need(cap == 2027 and control.ids == old.ids, "matched budget or field drift")
        cue = encode(tok,CUE)
        rq = dict(base, op="rank", input_ids=ids+prefix+cue, starts=starts, block=27, query="last")
        r,rec = stage(root,"rank",rq,lambda:rank(runtime,row,prefix,starts))
        chosen = choose(starts,r["masses"])
        need(r["starts"] == starts and r["selected"] == chosen and r["rank_input_sha256"] == digest(rq["input_ids"])
             and r["origin_input_sha256"] == n["input"] and r["cue_ids"] == cue, "rank binding")
        def substituted(start):
            return control.ids[:pos] + prefix[start:start+WIDTH] + control.ids[pos+WIDTH:]
        writers = []
        for name,tensor in [("control",control.ids)] + ([("middle",substituted(chosen))] if chosen is not None else []):
            ret, proj, wr = stream(name,tensor,control,cap)
            writers.append(dict(proj,request=digest(wr),ranges=control.ranges,input_tokens=len(tensor),
                                standalone=control.draft_count))
        e["window"] = dict(prompt=e["prompt"],prefix=n["prefix"],control_input=digest(control.ids),
                           slot=pos,starts=starts,inputs=[digest(substituted(s)) for s in starts],masses=r["masses"],
                           rank_request=digest(rq),rank_return=rec,rank_input=r["rank_input_sha256"],
                           native_input=n["input"],prompt_tokens=len(ids),block=r["block"],query_reads=r["query_reads"],
                           cue=cue,writers=writers)
    result = dict(evidence=e, blobs=blobs, case=digest(row), public_item=digest([row,examples,abi]), runtime=runtime.runtime)
    save(root/"capture.json", result)
    return result
