"""Build the literal owner packet from measured parents and signed public observations."""
import json
import os
import subprocess
from pathlib import Path
from .common import digest, need
from .owner import Owner, Waiting, approved, signed
from .store import canonical, load, save, sha_text

def parents(capture):
    from residual_assembly.policies import livecode_middle as middle
    e = dict(data=capture["evidence"],mode="literal",blobs=capture["blobs"])
    native = middle.native_answer(e)
    stalled = middle.stalled_prefix(e)
    handoff = middle.historical_writer(e,stalled,native)
    permitted = middle.window_contract(e,stalled)
    window = middle.highest_mass(e,permitted)
    result = middle.matched_writer(e,permitted,window,handoff)
    return native,handoff,result

def issued_record(root,row,examples,abi,capture,resident,owner):
    from residual_assembly.policies.livecode_public import index_error, SYNTAX
    from residual_assembly.policies.livecode_inverse import propose
    from residual_assembly.policies.livecode_edits import options, splice
    from residual_assembly.policies.livecode_trust import extract
    from . import scores
    _,hist,middle = parents(capture)
    blobs = dict(capture["blobs"])
    if all(not extract(text) for text in blobs.values()):
        return dict(evidence=dict(capture["evidence"],public=None),parents=blobs,publisher=None)
    raw = middle["raw"]
    src = owner.source(raw)
    code = extract(raw)
    pub = dict(abi=digest(abi["fn_name"]),suite=digest(examples),examples=list(map(digest,examples)),
               middle=src,history=None,alternates=[],inverse=None,menu=None)
    if src["run"] and src["run"]["status"]=="mismatch":
        patch = propose(code)
        if patch and "```" not in patch["code"]:
            edited = "```python\n"+patch["code"]+"\n```"
            reads = scores.inverse(root,row,patch,resident("cpu"))
            pub["inverse"] = dict(base=src["code"],producer=patch["producer_lines"],consumer=patch["consumer_lines"],
                                  candidate=owner.source(edited),reads=reads)
    base_raw, base = raw, src
    if not code and extract(hist["raw"]):
        from .repair import retry
        h = owner.source(hist["raw"])
        pub["history"] = h
        if h["run"] and h["run"]["exception"] in SYNTAX:
            for alt,proof in retry(root,row,hist["raw"],extract(hist["raw"]),h,examples,resident()):
                observation = owner.source(alt)
                blobs[observation["answer"]] = alt
                pub["alternates"].append(dict(proof,source=observation))
                if base is src and index_error(observation):
                    base_raw,base = alt,observation
    if index_error(base):
        code = extract(base_raw)
        run = base["run"]
        location = owner.observed[base["answer"]]["parser"].get("runtime_location")
        need(type(location) is dict and set(location)=={"line","statement"},
             "publisher IndexError requires a signed runtime_location from the public location guest")
        line, statement = location["line"],location["statement"]
        need(type(line) is int and 1<=line<=len(code.splitlines()) and code.splitlines()[line-1].strip()==statement,
             "signed failure location disagrees with source")
        owner.location = canonical(dict(answer_sha256=base["answer"],code_sha256=base["code"],
            request_sha256=run["request"],wire_sha256=run["wire"],first_example=run["first"],
            example_sha256=run["example"],line=line,statement=statement)).decode()
        choices = options(code,line,statement)
        candidates = []
        reads = scores.menu(root,row,code,examples[run["first"]],location,choices,resident("cpu")) if choices else {}
        pending = []
        for option in choices:
            edited = splice(base_raw,code,option["code"],extract)
            try:
                observed = owner.source(edited)
            except Waiting as err:
                pending.append(str(err))
            else:
                candidates.append(dict(observed,offsets=option["offsets"]))
        if pending:
            raise Waiting(f"{len(pending)} publisher menu requests ready in {root/'requests'}")
        pub["menu"] = dict(base=base["code"],origin=base["answer"],line=line,statement=sha_text(statement),
                           location=sha_text(owner.location),arity=len(choices[0]["offsets"]) if choices else 0,
                           candidates=candidates,reads=reads)
    return dict(evidence=dict(capture["evidence"],public=pub),parents=blobs,publisher=owner.issuer())

def apply_policy(root, model, package, row, trust):
    env = dict(os.environ,RA_LIVECODE_PUBLISHER_ROOT=trust)
    save(root/"ra-input.json",row)
    subprocess.run(["ra-compile",str(package/"policy.ra"),"-o",str(root/"livecode.tqc")],
                   check=True,env=env,stdout=subprocess.DEVNULL)
    result = subprocess.run(["ra-run",str(root/"livecode.tqc"),"--model",str(model),
                             "--prompt-file",str(root/"ra-input.json")],check=True,capture_output=True,env=env)
    trace = json.loads(result.stdout)
    need(type(trace["value"]) is str, "RA literal output required")
    save(root/"ra-result.json",trace)
    return trace["value"]

def finish(root,row,examples,abi,capture,resident,receipts,model,package):
    # Installed production CLI performs the policy decision and materializes the output.
    from prepare import verify_public_bytes
    from upstream.batch import batch
    try:
        owner = Owner(root,receipts,row,examples,abi)
        record = issued_record(root,row,examples,abi,capture,resident,owner)
        verify_public_bytes(record)
        body = dict(scope="reviewed-public-numeric-v1",records=[record])
        save(root/"for-owner.json",body)
        name = digest(body)+".issue.json"
        path = receipts/name if receipts else None
        if not path or not path.is_file():
            raise Waiting(f"Owner signature required on {root/'for-owner.json'}; return {name}")
        need(signed(load(path))==body, "signed policy envelope differs from measured public record")
        approved(row["prompt"])
        trust,proofs = batch([record["evidence"]])
        packet = dict(row=dict(evidence=record["evidence"],proof=proofs[0],mode="literal",blobs=record["parents"]))
        answer = apply_policy(root,model,package,packet,trust)
        native = capture["blobs"][record["evidence"]["native"]["answer"]]
        save(root/"answers.json",dict(native=native,ra=answer))
        print(root/"answers.json")
        return 0
    except Waiting as err:
        print(str(err))
        return 75
