"""Transport and routing check only. The synthetic token stream is never a real draw or grade."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from live_support.capture import capture
from live_support.common import digest, settings
from live_support.finish import apply_policy, issued_record
from live_support.inputs import prepare
from live_support.owner import Owner, Waiting
from live_support.render import render
from live_support.store import load, sha_text
from upstream.batch import batch
from prepare import verify_public_bytes

class FixtureTokenizer:
    def __init__(self, content):
        self.content = content
    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages)
    def encode(self, text, **kwargs):
        return list(text.encode())
    def decode(self, ids, **kwargs):
        return "".join({99:self.content,248046:"<|im_end|>"}[i] for i in ids)

def never(*args):
    raise AssertionError("unexpected model or writer invocation in fixture")

def fixture(case, root, answer):
    row,ex,abi = prepare(case)
    tok = FixtureTokenizer("</think>"+answer)
    eng = SimpleNamespace(tok=tok, runtime={"fixture":True})
    def draw(_, row):
        prompt,_ = render(tok,row,"posttrained")
        ids = tok.encode(prompt)
        return dict(id=row["id"],benchmark="livecodebench",arm="ordinary",hook=None,reasoning_enabled=True,
                    assistant_prefix=False,settings=settings(row["id"]),case_sha256=digest(row),prompt_sha256=sha_text(prompt),
                    input_ids_sha256=digest(ids),input_tokens=len(ids),token_ids=[99,248046],stop="eos",
                    prediction=answer,raw_generation=tok.decode([99,248046]),answer_channel="final",elapsed_seconds=1.0)
    captured = capture(root,row,ex,abi,eng,draw,never,never)
    owner = Owner(root,None,row,ex,abi)
    if "```" in answer:
        try:
            issued_record(root,row,ex,abi,captured,never,owner)
        except Waiting:
            path, = (root/"requests").glob("*.json")
            req = load(path)
            body = json.loads(req["stdin"])
            assert body["examples"]==ex and body["fn_name"] is None
            assert body["code"]=="print(len(input().split()))" and req["binding"]["answer"]==sha_text(answer)
            assert req["binding"]["wire_sha256"]==sha_text(req["stdin"])
            return
        raise AssertionError("unsigned reply accepted")
    record = issued_record(root,row,ex,abi,captured,never,owner)
    assert record["publisher"] is None and record["evidence"]["public"] is None
    assert record["evidence"]["history"] is None and record["evidence"]["window"] is None
    verify_public_bytes(record)
    # Fixture-only deployment trust exists exclusively in the child ra-run process.
    trust,proofs = batch([record["evidence"]])
    packet = dict(row=dict(evidence=record["evidence"],blobs=record["parents"],mode="literal",proof=proofs[0]))
    assert apply_policy(root,root/"fixture-no-checkpoint",PACKAGE,packet,trust)==answer

if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="livecode-injected-fixture-") as tmp:
        case = load(Path(__file__).with_name("item.json"))
        fixture(case,Path(tmp)/"public-request","```python\nprint(len(input().split()))\n```")
        fixture(case,Path(tmp)/"no-extraction","Synthetic fixture response.")
    print("Synthetic fixture passed. Native capture, publisher wire, absent-receipt stop and literal RA return. Zero public grades.")
