#!/usr/bin/env python3
"""Standalone, no-weight verification of the frozen 54 + 4 policy."""
from collections import Counter
from pathlib import Path
import hashlib
import json

from replay import HERE, evaluate, read_json


def run():
    expected = read_json((HERE/"verification/expected.json").read_bytes())
    refs = {r["prompt"]:r for r in expected}
    counts, seen = Counter(), set()
    changed = Counter()
    for line in (HERE/"fixtures/archive.jsonl").read_bytes().splitlines():
        row = read_json(line)
        result, stage = evaluate(row)
        key = row["row"]["evidence"]["prompt"]
        ref = refs[key]
        if key in seen:
            raise ValueError("duplicate record evidence")
        seen.add(key)
        for name,label in [("native","native"),("handoff","history"),("middle","middle"),("inverse","inverse"),("menu","menu")]:
            if stage[name]["sha"] != ref[label]:
                raise ValueError("intermediate byte parity: " + label)
        if result != "sha256:"+ref["output"]:
            raise ValueError("terminal byte parity")
        counts[ref["group"]] += 1
        changed["middle_vs_native"] += stage["middle"]["sha"] != stage["native"]["sha"]
        changed["menu_vs_middle"] += stage["menu"]["sha"] != stage["middle"]["sha"]
        changed["inverse_vs_middle"] += stage["inverse"]["sha"] != stage["middle"]["sha"]
    if set(refs) != seen or len(expected) != len(seen) or counts != {"original30":30,"independent24":24,"later4":4}:
        raise ValueError("incomplete roster")
    return dict(output_sha256_parity=counts, policy_sha256=hashlib.sha256((HERE/"policy.ra").read_bytes()).hexdigest(),
                changed_output_bytes=changed, original=read_json((HERE/"verification/original.json").read_bytes())["totals"])


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))
