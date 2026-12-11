#!/usr/bin/env python3
"""Prepare an authenticated, owner-reviewed future batch of literal RA inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from replay import evaluate, read_json
from upstream.batch import batch
from upstream.project import digest, public_run, unwrap_public
from residual_assembly.policies.livecode_edits import options, splice
from residual_assembly.policies.livecode_inverse import propose
from residual_assembly.policies.livecode_source import need
from residual_assembly.policies.livecode_trust import canonical, extract, hex_sha, keys, sha_text


def numeric_literal(text):
    """The dynamic owner interface accepts only finite, nested numeric values."""
    def numeric(x):
        if type(x) is list:
            return all(numeric(v) for v in x)
        return type(x) is int or (type(x) is float and math.isfinite(x))
    try:
        return numeric(read_json(text))
    except (ValueError,RecursionError):
        return False


def numeric_suite(examples, method):
    need(type(examples) is list and 0 < len(examples) <= 128, "bounded publisher suite")
    need(method is None or (type(method) is str and method.isascii() and method.isidentifier()), "functional ABI")
    for ex in examples:
        keys(ex,"input output testtype")
        kind = ex["testtype"]
        need(all(type(x) is str and len(x) <= 65536 for x in ex.values()), "publisher example bounds")
        need(kind == ("stdin" if method is None else "functional"), "publisher method")
        if kind == "stdin":
            items = ex["input"].split() + ex["output"].split()
        else:
            items = [*ex["input"].split("\n"),ex["output"]]
        need(items and all(numeric_literal(x) for x in items), "outside numeric publisher scope")


def verify_public_bytes(record):
    """Authenticate and reconstruct every full return from actual code and suite.

    The owner-signed body binds all receipts to this prompt/suite and to the
    returned bytes. The original wire includes the code, ABI and ordered suite.
    This function hashes bytes and parses syntax. It has no execution interface.
    """
    e, parents, issued = record["evidence"], record["parents"], record["publisher"]
    for address,raw in parents.items():
        need(hex_sha(address) == sha_text(raw), "corrupt parent bytes")
    p = e["public"]
    if p is None:
        need(issued is None and all(not extract(raw) for raw in parents.values()),
             "nonempty future sources require an authenticated publisher suite")
        return
    keys(issued,"method examples returns location")
    method, suite = issued["method"], issued["examples"]
    numeric_suite(suite,method)
    need(p["suite"] == digest(suite) and p["abi"] == digest(method) and
         p["examples"] == list(map(digest,suite)), "publisher example identity")
    seen = set()
    def check(src, raw):
        code = extract(raw)
        need(src["answer"] == sha_text(raw) and src["code"] == sha_text(code), "raw extraction")
        v = src["run"]
        if not code:
            need(v is None,"unexpected empty extraction result")
            return
        need(type(v) is dict, "publisher result missing")
        addr = v["receipt"]
        blob = issued["returns"][addr]
        need(type(blob) is str and sha_text(blob) == addr, "sandbox return SHA")
        rec = read_json(blob)
        manifest,result = unwrap_public(rec)
        need(manifest == v["manifest"] and rec["request_sha256"] == v["request"], "owner request identity")
        need(public_run(raw,code,method,suite,result,addr,manifest) == v, "publisher projection")
        seen.add(addr)
    check(p["middle"],parents[p["middle"]["answer"]])
    if p["history"]:
        check(p["history"],parents[p["history"]["answer"]])
    for a in p["alternates"]:
        check(a["source"],parents[a["source"]["answer"]])
    inv = p["inverse"]
    if inv:
        patch = propose(extract(parents[p["middle"]["answer"]]))
        need(patch is not None and "```" not in patch["code"], "unavailable inverse")
        check(inv["candidate"],"```python\n"+patch["code"]+"\n```")
    m = p["menu"]
    if m is None:
        need(issued["location"] is None, "unexpected source location")
    if m:
        location = issued["location"]
        need(type(location) is str and sha_text(location) == m["location"], "location return SHA")
        loc = read_json(location)
        keys(loc,"answer_sha256 code_sha256 request_sha256 wire_sha256 first_example example_sha256 line statement")
        raw = parents[m["origin"]]
        code = extract(raw)
        statement = code.splitlines()[m["line"]-1].strip()
        base = m["candidates"][0] if m["arity"] else next(
            x for x in [p["middle"], *(a["source"] for a in p["alternates"])] if x["answer"] == m["origin"])
        full = base["run"]
        need(sha_text(statement) == m["statement"] and loc == dict(answer_sha256=m["origin"],code_sha256=m["base"],
             request_sha256=full["request"],wire_sha256=full["wire"],first_example=full["first"],
             example_sha256=full["example"],line=m["line"],statement=statement), "IndexError location")
        edits = options(code,m["line"],statement)
        for changed,src in zip(edits,m["candidates"],strict=True):
            check(src,splice(raw,code,changed["code"],extract))
    need(seen == set(issued["returns"]), "unexpected extra publisher returns")


def prepare(body, allowed):
    keys(body,"scope records")
    need(body["scope"] == "reviewed-public-numeric-v1", "owner scope")
    records = body["records"]
    need(type(records) is list and 0 < len(records) <= 4096,"batch size")
    for record in records:
        keys(record,"evidence parents publisher")
        need(record["evidence"]["prompt"] in allowed, "prompt outside owner's benign allowlist")
        verify_public_bytes(record)
    root,proofs = batch([r["evidence"] for r in records])
    rows = [dict(row=dict(evidence=r["evidence"],proof=proof,mode="literal",blobs=r["parents"]))
            for r,proof in zip(records,proofs)]
    # The operator supplies the independent signature before this invocation.
    # Exercise the complete SSA path with literal inputs before printing the root.
    old = os.environ.get("RA_LIVECODE_PUBLISHER_ROOT")
    try:
        os.environ["RA_LIVECODE_PUBLISHER_ROOT"] = root
        for row in rows:
            evaluate(row)
    finally:
        if old is None:
            os.environ.pop("RA_LIVECODE_PUBLISHER_ROOT",None)
        else:
            os.environ["RA_LIVECODE_PUBLISHER_ROOT"] = old
    return root,rows


def signed_body(packet, key):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    keys(packet,"body signature")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(
        bytes.fromhex(packet["signature"]),canonical(packet["body"]))
    return packet["body"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packet",type=Path)
    ap.add_argument("--owner-key",required=True,type=Path,help="trusted Ed25519 verify key in hex")
    ap.add_argument("--allowlist",required=True,type=Path,help="trusted reviewed prompt SHA-256 values, one per line")
    ap.add_argument("-o","--output",type=Path,required=True)
    args = ap.parse_args()
    need(args.packet.stat().st_size <= 256*1024*1024, "owner packet too large")
    packet = read_json(args.packet.read_bytes())
    body = signed_body(packet,args.owner_key.read_text().strip())
    allowed = set(map(hex_sha,args.allowlist.read_text().splitlines()))
    root,rows = prepare(body,allowed)
    with tempfile.NamedTemporaryFile(dir=args.output.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            for row in rows:
                f.write(canonical(row)+b"\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(root)


if __name__ == "__main__":
    main()
