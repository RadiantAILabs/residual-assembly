#!/usr/bin/env python3
"""Execute frozen model operands on the policy, then verify the 500 original UTF-8 answers."""
import argparse
import csv
import io
import json
import struct
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE / "archive"))
from inputs import GEN, MANIFEST, SCALAR, Sources, model_records, native_rows, shards
from replay import ArchiveReads
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longmem import operations as ops
from residual_assembly.policies._longmem.live import MEMBERS, verify_member
from residual_assembly.policies._longmem.util import digest, require, sha


def framed(outputs, indices):
    h = sha256()
    for i in indices:
        value = outputs[i]
        h.update(struct.pack(">IQ", i, len(value)))
        h.update(value)
    return h.hexdigest()


def verify(src, outputs, native_outputs, changed_scalar, empty_attempts):
    # Only the evaluator accesses expected prediction strings, output commitments and split labels.
    native = {i: rec["prediction"].encode() for i, rec in shards(src)}
    require(native_outputs == native, "Native answer bytes differ")
    previous = native.copy()
    scalar_changes = []
    for row in csv.DictReader(io.StringIO(src.read("overnight", MANIFEST).decode()), delimiter="\t"):
        if row["kind"] == "scalar_json_string":
            i = int(row["member"])
            scalar_changes.append(i)
            expected = src.json("pilot", f"{SCALAR}/receipts/{i:03d}.json")["value"]
            require(digest(expected) == row["sha256"], "Historical scalar string pin mismatch")
            previous[i] = expected.encode()
    require(sorted(changed_scalar) == sorted(scalar_changes), "Historical admission differs")
    require(framed(previous, sorted(previous)) == "407c895280bc9e901e838493acc213a1a494d3d173e63b19ca227fab0e93a177",
            "Predecessor panel differs")
    final = previous.copy()
    audit = src.json("overnight", "memory_live_audit/study/counts.json")
    verified = audit["witness"]
    final[verified["index"]] = verified["delivered_utf8"].encode()
    require(empty_attempts == [verified["index"]], "Empty read decisions differ")
    require(len(outputs) == 500 and outputs == final, "Final byte comparison failed")
    split = list(csv.DictReader(io.StringIO(src.read("overnight", "memory_general/study/exposure.tsv").decode()),
                                delimiter="\t"))
    panels = {}
    records = src.json("overnight", GEN)["comparison"]
    for group in ("all", "dev", "archive"):
        indices = sorted(int(r["index"]) for r in split if group == "all" or r["split"] == group)
        panel = framed(outputs, indices)
        require(panel == records[group]["output_sha256"] and len(indices) == records[group]["rows"],
                "Ordered output commitment differs")
        panels[group] = dict(rows=len(indices), exact_bytes=sum(outputs[i] == final[i] for i in indices),
                             total_utf8_bytes=sum(len(outputs[i]) for i in indices),
                             equal_to_predecessor=sum(outputs[i] == previous[i] for i in indices), sha256=panel)
    return panels


def run(pilot, overnight, tokenizer):
    from transformers import AutoTokenizer
    src = Sources(pilot, overnight)
    for name in MEMBERS:
        if not name.startswith("model.safetensors"):
            verify_member(tokenizer, name)
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    adapter = ArchiveReads(tok, *model_records(src, tok))
    config = compile_program(BUNDLE / "longmem.ra")
    answers, native_outputs, changed_scalar, empty_attempts = {}, {}, [], []
    with ops.supplied_reads(adapter):
        for i, row in native_rows(src, tok):
            executed = execute(config, {"row": row}, full_trace=True)
            values = {s["let"]: s["value"] for s in executed["trace"] if "let" in s}
            if "native" in values:
                native_outputs[i] = values["native"].encode()
            else:
                # Audit the two bypassed native channels separately from executed policy calls.
                native_outputs[i] = ops.native_final(row["native_stream"]["decoded"]).encode()
            if values["admissible"]:
                changed_scalar.append(i)
            if "read" in values:
                empty_attempts.append(i)
            answers[i] = executed["value"].encode()
    panels = verify(src, answers, native_outputs, changed_scalar, empty_attempts)
    require(adapter.calls == Counter(historical_scalar=4, grounds=8, relation_reads=4, scalar_claims=4,
                                      empty_reads=1, empty_claims=1), "Archive read counts differ")
    return dict(panels=panels, native_token_streams=len(native_outputs), scalar_accepted=len(changed_scalar),
                native_policy_calls=len(native_outputs)-len(changed_scalar),
                sparse_empty_accepted=len(empty_attempts), model_reads_replayed=dict(adapter.calls),
                newly_generated_archive_tokens=0, official_judge_calls=0, skipped_rows=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path, help="Historical benchmarks directory")
    parser.add_argument("--overnight", required=True, type=Path, help="Overnight source tree")
    parser.add_argument("--tokenizer", type=Path, help="Pinned tokenizer files; defaults to pilot/incoming/checkpoint")
    args = parser.parse_args()
    print(json.dumps(run(args.pilot, args.overnight, args.tokenizer or args.pilot / "incoming/checkpoint"),
                     indent=2, sort_keys=True, allow_nan=False))
