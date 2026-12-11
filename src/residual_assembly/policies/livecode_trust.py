"""Content authentication for the custodian's redacted predecision evidence."""
import hashlib
import json
import os
import re

from .livecode_source import need

ARCHIVE_ROOT = "337632d7d37084418fdb184a80581f30ca77bb322893ac6216da428f7f258e73"
DEMO_ROOT = "46437682bab92c12475f99ec552482a4a8106fad8ddd5f26678c4c75f1739bed"
EMPTY = hashlib.sha256(b"").hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode())


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def leaf(obj):
    return sha_bytes(b"livecode-predecision-v1\0" + canonical(obj))


def node(left, right):
    return sha_bytes(b"livecode-pair-v1\0" + bytes.fromhex(left) + bytes.fromhex(right))


def hex_sha(value):
    need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def keys(obj, names):
    need(type(obj) is dict and set(obj) == set(names.split()), "unexpected receipt fields")


def integer(value, lo, hi):
    need(type(value) is int and lo <= value <= hi, "integer outside protocol bounds")
    return value


def authenticate(row):
    keys(row, "evidence proof mode blobs")
    need(row["mode"] in ("address", "literal"), "output mode")
    e = row["evidence"]
    need(len(canonical(e)) <= 1048576, "receipt projection too large")
    root = leaf(e)
    proof = row["proof"]
    need(type(proof) is list and len(proof) <= 32, "Merkle path")
    for entry in proof:
        need(type(entry) is list and len(entry) == 2 and entry[0] in ("left", "right"), "Merkle sibling")
        sibling = hex_sha(entry[1])
        root = node(sibling, root) if entry[0] == "left" else node(root, sibling)
    # A future batch root is deployment configuration installed by the trusted
    # public-only owner. A prediction never supplies a key, root, path or code.
    trusted = os.environ.get("RA_LIVECODE_PUBLISHER_ROOT")
    need(root in (ARCHIVE_ROOT, DEMO_ROOT, trusted), "untrusted predecision evidence")
    need(root in (ARCHIVE_ROOT, DEMO_ROOT) or row["mode"] == "literal", "future batches require literal output")
    keys(e, "version model protocol prompt format native history window public")
    need(type(e["version"]) is int and e["version"] == 1 and e["protocol"] in ("screened", "enrolled"),
         "evidence protocol")
    need(e["model"] == "a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd", "Qwen checkpoint")
    hex_sha(e["prompt"])
    blobs = row["blobs"]
    need(type(blobs) is dict and len(blobs) <= 6, "source material")
    for key, value in blobs.items():
        hex_sha(key)
        need(type(value) is str and len(value) <= 2000000 and sha_text(value) == key, "raw source custody")
    return dict(data=e, mode=row["mode"], blobs=blobs)


def answer(e, address):
    hex_sha(address)
    raw = e["blobs"].get(address)
    if e["mode"] == "literal":
        need(raw is not None, "literal parent bytes required")
    return dict(sha=address, raw=raw)


def extract(text):
    lines = text.strip().split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2]+1:fences[-1]]) if len(fences) >= 2 else ""


def materialize(e, chosen):
    parents = [e["data"]["native"], e["data"]["history"]]
    w = e["data"]["window"]
    if w:
        parents.extend(w["writers"])
    pub = e["data"]["public"]
    if pub:
        parents.extend(x["source"] for x in pub["alternates"])
    need(set(e["blobs"]) <= {x["answer"] for x in parents if x}, "only upstream parent bytes are permitted")
    if e["mode"] == "address":
        return "sha256:" + chosen["sha"]
    need(type(chosen["raw"]) is str and sha_text(chosen["raw"]) == chosen["sha"], "unavailable output bytes")
    return chosen["raw"]
