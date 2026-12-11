#!/usr/bin/env python3
"""Trusted producer of original Qwen native/rank/writer stage returns on an existing device."""
import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from replay import read_json
from upstream.project import format_features
from upstream.render import render
from residual_assembly.policies.livecode_source import candidate_layouts, choose, digest, layout, need, replay, WIDTH
from residual_assembly.policies.livecode_trust import canonical, hex_sha, keys, sha_bytes, sha_text

HERE = Path(__file__).resolve().parent

def capture(args):
    row=read_json(args.prompt_file.read_bytes())
    keys(row,"prompt benchmark")
    text=row["prompt"]
    need(row["benchmark"]=="livecodebench" and type(text) is str and len(text)<=100000 and "<|" not in text,
         "invalid reviewed programming prompt")
    allowed=set(map(hex_sha,args.allowlist.read_text().splitlines()))
    need(sha_text(text) in allowed,"trusted reviewed prompt allowlist")
    parent=None
    if args.action=="writers":
        need(args.native and args.native_allowlist,"writers require a separately reviewed native stream")
        raw=args.native.read_bytes()
        need(sha_bytes(raw) in set(map(hex_sha,args.native_allowlist.read_text().splitlines())),"native stream outside review")
        parent=read_json(raw)
        need(digest(parent["receipt"])==parent["sha256"] and parent["receipt"]["request"]["prompt"]==sha_text(text)
             and parent["receipt"]["request"]["stage"]=="native","foreign native return")
    pins=HERE/"upstream/model.sha256"
    need(sha_bytes(pins.read_bytes())=="a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd","model manifest")
    for line in pins.read_text().splitlines():
        pin,name=line.split()
        hd=hashlib.sha256()
        with (args.model/name).open("rb") as stream:
            for block in iter(lambda:stream.read(1048576),b""):
                hd.update(block)
        need(hd.hexdigest()==pin,"checkpoint source")
    import torch
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    from upstream.native_draw import draw
    from upstream.middle_read import rank
    from upstream.middle_writer import writer
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    model,info=Qwen3_5ForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True,
        trust_remote_code=False,use_safetensors=True,attn_implementation="sdpa",output_loading_info=True)
    need(not any(info.get(k) for k in ("missing_keys","mismatched_keys","error_msgs")),"incomplete model")
    device=args.device
    model.eval().requires_grad_(False).to(device)
    effective_dtype = str(next(model.parameters()).dtype)
    backend = model.config._attn_implementation
    need(effective_dtype == "torch.bfloat16" and backend == "sdpa", "effective model runtime")
    runtime = dict(torch=version("torch"), transformers=version("transformers"), tokenizers=version("tokenizers"),
                   attention=backend, dtype=effective_dtype, device=device)
    if device == "cuda":
        runtime["accelerator"] = torch.cuda.get_device_name()
    engine=SimpleNamespace(model=model,tok=tok,device=device)
    args.output.mkdir(exist_ok=False,parents=True)
    def seal(name,request,value):
        body=dict(request=dict(request,stage=name,model=sha_bytes(pins.read_bytes()),device=device,dtype="bfloat16",
                               attention="sdpa",runtime=runtime,prompt=sha_text(text)),value=value)
        blob=canonical(dict(receipt=body,sha256=digest(body)))+b"\n"
        target = args.output/(name+".json")
        temporary = args.output/(name+".partial")
        with temporary.open("xb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,target)
    with torch.inference_mode():
        if args.action=="native":
            need(args.seed is not None and 0<=args.seed<2**32,"registered native seed")
            seal("native",dict(seed=args.seed,cap=32768),draw(engine,row,args.seed))
            return
        n=parent["receipt"]["value"]
        need(parent["receipt"]["request"]["model"]==sha_bytes(pins.read_bytes()) and
             n["input_ids_sha256"]==digest(tok.encode(render(tok,row,"posttrained")[0],add_special_tokens=False)),
             "native prompt/model")
        trace=n["token_ids"]
        audit,draft=replay(trace,tok)
        if draft is None:
            return
        need("<|" not in draft,"template control in writer handoff")
        control=layout(tok,text,draft)
        origin=dict(origin=parent["sha256"],prefix=audit["prefix_sha256"])
        def generate(name,ids,cap):
            seal(name,dict(origin,input=digest(ids),ranges=control.ranges,cap=cap),writer(engine,ids,control.ranges,cap))
        generate("historical",control.ids,2045)
        f=format_features(text,args.publisher)
        if args.protocol=="screened" and not (f["samples"] and (not f["nonnumeric"] or f["structures"])):
            return
        prefix=trace[:30720]
        control,pos,starts=candidate_layouts(tok,text,prefix)
        measured=rank(engine,row,prefix,starts)
        seal("rank",dict(origin,addresses=digest(starts)),measured)
        generate("control",control.ids,2027)
        pick=choose(starts,measured["masses"])
        if pick is not None:
            ids=control.ids.copy()
            ids[pos:pos+WIDTH]=prefix[pick:pick+WIDTH]
            generate("middle",ids,2027)
        # With no legal window the identical control request supplies both streams.

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["native","writers"])
    for name in ("model","prompt-file","allowlist","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    ap.add_argument("--seed",type=int)
    ap.add_argument("--native",type=Path)
    ap.add_argument("--native-allowlist",type=Path)
    ap.add_argument("--publisher",choices=["atcoder","leetcode"],required=True)
    ap.add_argument("--protocol",choices=["screened","enrolled"],default="screened")
    capture(ap.parse_args())
