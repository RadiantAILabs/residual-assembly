#!/usr/bin/env python3
"""Translate one original, signed publisher-only sandbox return; never run the source."""
import argparse
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from prepare import numeric_suite
from replay import read_json
from upstream.project import public_run, unwrap_public
from residual_assembly.policies.livecode_source import digest, need
from residual_assembly.policies.livecode_trust import canonical, extract, hex_sha, sha_bytes, sha_text
from residual_assembly.policies.livecode_public import public_result


def project(phase, trusted_key, blob, raw, method, suite):
    need(phase["public_key"] == trusted_key and phase["body"]["phase"] == "public-signature", "public owner key/phase")
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(trusted_key)).verify(
        bytes.fromhex(phase["signature"]),canonical(phase["body"]))
    numeric_suite(suite,method)
    rec = read_json(blob)
    manifest,v = unwrap_public(rec)
    pin = sha_bytes(blob)
    files = phase["body"]["files"]
    need(files["PUBLIC.sha256"] == manifest and files["evidence/requests/"+hex_sha(v["wire_sha256"])+".json"] == pin,
         "signed publisher request/return identity")
    code = extract(raw)
    run = public_run(raw,code,method,suite,v,pin,manifest)
    need(run["request"] == rec["request_sha256"],"owner request identity")
    src = dict(answer=sha_text(raw),code=sha_text(code),run=run)
    public_result(dict(suite=digest(suite),abi=digest(method),examples=list(map(digest,suite))), src)
    return src


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("public-signature","owner-key","receipt","raw-answer","suite","method"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args()
    source=project(read_json(args.public_signature.read_bytes()),args.owner_key.read_text().strip(),
                   args.receipt.read_bytes(),args.raw_answer.read_bytes().decode("utf-8"),
                   read_json(args.method.read_bytes()),read_json(args.suite.read_bytes()))
    print(json.dumps(source,sort_keys=True))
