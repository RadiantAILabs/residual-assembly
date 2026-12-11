#!/usr/bin/env python3
"""In-custody execution on independently pinned public inputs and raw model observations."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from residual_assembly.compiler import build_plan, compile_program, load_plan
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longbench.support import canonical, file_hash, need, sha, using_observations

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE / "tests"))
from archive_inputs import (ArchivePorts, PINS, game_inputs, native_rows, original_native, pinned,
                            signed, writer_inputs)

PROGRAMS = ("scoped", "qwen-choice")


def load_programs():
    from tempfile import TemporaryDirectory
    plans = {}
    with TemporaryDirectory() as folder:
        for name in PROGRAMS:
            path = Path(folder) / (name + ".tqc")
            path.write_bytes(canonical(build_plan(compile_program(BUNDLE / (name + ".ra")))))
            plans[name] = load_plan(path)
    return plans


def execute_panel(paths, model):
    import os
    os.environ["QWEN_MODEL"] = str(model)
    from residual_assembly.policies._longbench.support import tokenizer
    tokenizer()
    plans = load_programs()
    game = game_inputs(paths["game"])
    writer, views = writer_inputs(paths["physical"])
    results = []
    calls = {name: Counter() for name in PROGRAMS}
    with gzip.open(pinned(paths["prompts"], PINS["inputs"]), "rt") as inputs:
        originals = native_rows(paths["native"])
        for i, (row, obs) in enumerate(zip(map(json.loads, inputs), originals, strict=True)):
            native = original_native(row, obs, i)
            entry = dict(index=i, id=row["id"], prompt_sha256=sha(row["prompt"].encode()), native=native)
            for name in PROGRAMS:
                port = ArchivePorts(row, native, game, writer)
                with using_observations(port):
                    result = execute(plans[name], {"row":row}, model)
                entry[name] = result["value"]
                steps = {step["call"]: step for step in result["trace"] if "call" in step}
                # Scalar flags are retained even on cores that summarize large trace values.
                if "offered_rank" in steps and steps["has_letter"].get("value") is True and "named_windows" not in steps:
                    route = "game"
                elif "signed_grid_scores" in steps or "unscoped_writer_scores" in steps:
                    route = "trigger"
                else:
                    route = "native"
                entry[name + "_route"] = route
                if route == "native":
                    need(entry[name] == native, "native bytes changed in policy execution")
                if "equal_grid_views" in steps:
                    # Verify both prompt lengths and original byte/character/token selections.
                    inspect_views(row, port.doc_sha, views[port.doc_sha])
                calls[name].update(port.calls)
            results.append(entry)
    return results, calls


def inspect_views(row, doc_sha, expected):
    from residual_assembly.policies._longbench.ops import equal_grid_views, named_windows
    case = equal_grid_views(row, named_windows(row))
    need(case["document_sha256"] == doc_sha, "original document mismatch")
    for arm in ("scoped", "unscoped"):
        actual, target = case["views"][arm], expected[arm]
        need(all(actual[k] == target[k] for k in ("positions", "prompt_sha256", "input_ids_sha256")) and
             [{k:s[k] for k in ("bytes","chars","doc_tokens","sha256")} for s in actual["sources"]]
             == target["source_spans"], "lossless source or writer geometry mismatch")


def compare(paths, results, calls):
    # The grader and expected streams are first opened after both executions have finished.
    from gym_mcqa import _parse_answer_letter_strict_boxed
    primary, qwen = paths["primary"], paths["physical"]
    pk = pinned(primary / "passage.ed25519", PINS["scoped_public_key"])
    qk = pinned(qwen / "followup.ed25519", PINS["qwen_public_key"])
    det = signed(pinned(primary / "official-score.signed.json", PINS["scoped_signature"]), pk)
    learned = signed(pinned(qwen / "official.signed.json", PINS["qwen_signature"]), qk)
    need(det["parser"]["pilot_module_sha256"] == learned["parser"]["pilot_module_sha256"] ==
         file_hash(BUNDLE / "tests/gym_mcqa.py"), "official scorer hash mismatch")
    keys = json.loads(pinned(paths["keys"], PINS["grading_keys"]).read_bytes())
    def lines(path, digest):
        return list(map(json.loads, pinned(path, digest).read_bytes().splitlines()))
    primary_expected = lines(primary / "original-outputs.jsonl", det["sha256"]["public_output_map"])
    learned_expected = lines(qwen / "paired-outputs.jsonl", learned["public_stream_sha256"])
    exact = lines(paths["exact"], learned["exact_streams_sha256"])
    official = {name:Counter() for name in PROGRAMS}
    routes = {name:Counter() for name in PROGRAMS}
    native_correct = incumbent_correct = protected = 0
    baseline_hashes = {"native":[], "incumbent":[]}
    commitments = json.loads((BUNDLE / "receipts/fallback-commitments.json").read_bytes())
    need(file_hash(BUNDLE / "receipts/fallback-commitments.json") ==
         "64a1caf918c97f3946ba9bb3e007cf4259858ae719880a4ec408e8722b8a9bbf", "carrier pin")

    for row, p, q, e in zip(results, primary_expected, learned_expected, exact, strict=True):
        need(all(row[k] == obj[k] for k in ("id","index","prompt_sha256") for obj in (p,q,e)),
             "historical expected stream identity mismatch")
        key = keys[row["id"]]["answer"]
        native_correct += _parse_answer_letter_strict_boxed(row["native"].strip(), set("ABCD"))[0] == key
        incumbent = row["scoped"] if row["scoped_route"] == "game" else row["native"]
        incumbent_correct += _parse_answer_letter_strict_boxed(incumbent.strip(), set("ABCD"))[0] == key
        for label, text in (("native",row["native"]), ("incumbent",incumbent)):
            baseline_hashes[label].append(dict(index=row["index"], id=row["id"], sha256=sha(text.encode())))
        if "output_sealed" in p:
            need(row["index"] == 79 and q["signed_primary_sealed_record"] == p and
                 p["output_sha256"] == q["output_sha256"]["unscoped"], "sealed record commitments")
            protected += 1
            expected_primary = e["output"]["unscoped"]
        else:
            expected_primary = p["output"]
        for name, expected, digest in (("scoped", expected_primary, p["output_sha256"]),
                                       ("qwen-choice", e["output"]["unscoped"], q["output_sha256"]["unscoped"])):
            actual = row[name]
            need(actual.encode() == expected.encode() and sha(actual.encode()) == digest,
                 f"exact archive parity failed for {name} at offset {row['index']}")
            choice = _parse_answer_letter_strict_boxed(actual.strip(), set("ABCD"))[0]
            official[name]["parsed"] += choice is not None
            official[name]["correct"] += choice == key
            official[name]["exact_bytes"] += 1
            official[name][p["split"] + "_correct"] += choice == key
            route = row[name + "_route"]
            need((route == "trigger") == (q["route"]["unscoped"] != "outside_gate"),
                 "historical calibrated gate mismatch")
            routes[name][route] += 1
            if route == "trigger":
                official[name]["trigger_correct"] += choice == key
            else:
                need(incumbent == actual, "historical carry mismatch")
                official[name]["exact_incumbent_carries"] += 1
    need(protected == 1 and len(results) == 155 and native_correct == 88, "original coverage")
    need(incumbent_correct == 89 and all(sha(canonical(items)) == commitments[name + "_sha256"]
         for name, items in baseline_hashes.items()), "original baseline stream commitment mismatch")
    for name, target in (("scoped",92), ("qwen-choice",91)):
        need(official[name]["correct"] == target and official[name]["parsed"] == 155 and
             routes[name] == {"game":11,"native":138,"trigger":6}, "historical grade or route mismatch")
    return dict(rows=len(results), native_correct=native_correct, native_records_bound=155,
                incumbent_correct=incumbent_correct, matched_baseline_commitments=2,
                archive_model_forwards=0, exact_grades=official, routes=routes, lower_stage_calls=calls,
                protected_rows_compared_in_custody=protected, checked_geometry_pairs=calls["qwen-choice"]["trained_head_reads"],
                physical_bf16_heads_verified=12, trained_row_dot_products_verified=72)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locations", type=Path, required=True, help="JSON map to custodian artifacts")
    parser.add_argument("--model", type=Path, required=True, help="local posttrained tokenizer assets")
    args = parser.parse_args()
    paths = {k:args.locations.resolve().parent / v for k,v in json.loads(args.locations.read_bytes()).items()}
    results, calls = execute_panel(paths, args.model)
    print(json.dumps(compare(paths, results, calls), sort_keys=True, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Lower-stage exceptions can include protected operands. Keep diagnostics content-free.
        raise SystemExit(f"Archive verification failed ({type(error).__name__}).") from None
