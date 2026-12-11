#!/usr/bin/env python3
"""Replay first, then join separate grade/byte evidence. The default needs only Python."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare import ROOT, canonical_sha, d, load_json, unique

PROGRAMS = {
    "policy": ("d003a7ee638febc0385b12db4fc475ff32d0fba91969b940d858271ec8bdfdeb",
               "b65c89168f3f61a66d54578c2aee3070519a88c9c1ef6815ba4ceba6f86b9187"),
    "prior": ("7d848dcd9a1739d23c14dc707c2922cdc47caaace36c38000e457363311db577",
              "a42336f7b033e52532de53b65165f848eb838e8b800c8aa54d86b0a452a630cc"),
}
OPERATIONS = {f.__name__: f for f in (
    d.readings, d.prior_readings, d.native_letter, d.candidate_pair, d.forward_vote, d.reverse_vote,
    d.blind_prediction, d.match_prediction, d.guard_agreement, d.original_output, d.rank_rotations,
    d.repeats_incumbent, d.common_second, d.has_letter, d.answer_text)}
OPERATIONS["select"] = lambda test, yes, no: yes if test else no


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, msg):
    if not test:
        raise ValueError(msg)


def runner(program, compiled):
    src, artifact = (ROOT / (program + suffix) for suffix in (".ra", ".tqc"))
    require((file_sha(src), file_sha(artifact)) == PROGRAMS[program], "Registered GPQA program differs")
    if compiled:
        from residual_assembly.compiler import build_plan, compile_program, load_plan
        from residual_assembly.runtime.policy import execute
        config = load_plan(artifact)
        require(build_plan(compile_program(src)) == load_json(artifact), "Recompiled plan differs")

        def run(entry):
            result = execute(config, entry, full_trace=True)
            return result["value"], {s["let"]: s["value"] for s in result["trace"] if "let" in s}
        return run
    steps = load_json(artifact)["operands"]["steps"]

    def run(entry):
        d.fields(entry, "row")
        values = dict(entry)
        for s in steps:
            if "let" in s:
                values[s["let"]] = OPERATIONS[s["call"]](*(values[a] for a in s["args"]))
            elif "unless" not in s or not values[s["unless"]]:
                return values[s["return"]], values
        raise ValueError("Missing terminal return")
    return run


def output_sha(value, row):
    if "text" not in row["native"] and value == "sha256:" + row["native"]["sha256"]:
        return row["native"]["sha256"]
    return d.text_sha(value)


def emitted_letter(value, row):
    if "text" not in row["native"] and value == "sha256:" + row["native"]["sha256"]:
        return d.native_letter(row)
    return next((m for m in reversed(d.answer_markers(value)) if m is not None), "")


def capture(cohort, compiled):
    partial = cohort == "physics3"
    run = runner("prior" if partial else "policy", compiled)
    lines = (ROOT / "fixtures" / (cohort + ".jsonl")).read_text().splitlines()
    provenance = load_json(ROOT / "verification" / (cohort + ".provenance.json"))
    rows = []
    for i, (line, ref) in enumerate(zip(lines, provenance, strict=True)):
        entry = json.loads(line, object_pairs_hook=unique)
        row = entry["row"]
        require(ref["index"] == i and ref["entry_sha256"] == canonical_sha(entry)
                and ref["prompt_sha256"] == row["source_sha256"], "Input receipt binding differs")
        value, s = run(entry)
        native = s["native"]
        incumbent, result = emitted_letter(s["prior"], row), emitted_letter(value, row)
        require(incumbent == s["incumbent"] and result == (s.get("runner") or incumbent),
                "Returned output bytes disagree with the stage trace")
        rows.append(dict(index=i, id=ref["id"], native=native, prior=incumbent, rank=result,
                         panel=s.get("panel"), prior_sha=output_sha(s["prior"], row),
                         output_sha=output_sha(value, row), native_sha=row["native"]["sha256"],
                         output=value, forward=s["forward"], reverse=s["reverse"], match=s["match"],
                         proposal=s.get("runner") or None, ref=ref))
    return rows


def development(rows, grades):
    aggregate = grades["graded_aggregate"]
    vector = []
    for r in rows:
        n, panel = r["native"], r["panel"]
        alt = (d.common_second(panel) if d.repeats_incumbent(panel, n) else "") or n
        vector.append(dict(index=r["index"], id=r["id"], native=n, prior=r["prior"],
                           rank=r["rank"], native_relative=alt, ranks=panel))
    require(canonical_sha(vector) == aggregate["decision_vector_sha256"], "Original ordered decision vector differs")
    require(len(rows) == aggregate["n"] and sum(len(r["panel"]) for r in rows) == aggregate["rotated_views"]
            and sum(d.repeats_incumbent(r["panel"], r["prior"]) for r in rows) == aggregate["repeated_incumbent"],
            "Historical denominator differs")
    return aggregate


def physics(rows, grades, rank):
    aggregate = grades["graded_aggregate"]
    vector = []
    for r in rows:
        if rank:
            ref = r["ref"]
            vector.append(dict(index=r["index"], id=r["id"], view_receipt=ref["rank_receipt_sha256"],
                               views=len(r["panel"]), native=ref["native_file_sha256"], prior=ref["search_container_sha256"],
                               control_letter=r["prior"], proposal=r["proposal"], decision="replace" if r["proposal"] else "keep",
                               prior_text_sha256=r["prior_sha"], rank_text_sha256=r["output_sha"]))
        else:
            vector.append(dict(id=r["id"], native_text_sha256=r["native_sha"], prior_text_sha256=r["output_sha"]))
    expected = aggregate["decision_vector_sha256"] if rank else grades["output_vector_sha256"]
    require(canonical_sha(vector) == expected and len(rows) == aggregate["n"], "Graded physics output vector differs")
    return aggregate


def check_archive_seal():
    manifest = ROOT / "verification/ARCHIVE.sha256"
    require(file_sha(manifest) == "96220a9f2c2d42edadf6209525eddd19beeef80ba1f63d5047c1de1f8176f528", "Archive projection manifest differs")
    for line in manifest.read_text().splitlines():
        pin, name = line.split()
        require(file_sha(ROOT / name) == pin, "Sealed archive member differs: " + name)


def verify(compiled=False):
    cohorts = ("development26", "physics12", "physics3")
    # All predictions are completed before opening the first grade sidecar.
    results = {c: capture(c, compiled) for c in cohorts}
    check_archive_seal()
    ids = [r["id"] for rows in results.values() for r in rows]
    require(len(ids) == len(set(ids)) == 41, "Cohorts overlap or have missing rows")
    metrics = {}
    for c in cohorts:
        grades = load_json(ROOT / "verification" / (c + ".grades.json"))
        if c == "development26":
            metrics[c] = development(results[c], grades)
        else:
            metrics[c] = physics(results[c], grades, c == "physics12")
    return dict(engine="shared compiled core" if compiled else "pinned GPQA plan verifier",
                artifact_sha256=PROGRAMS["policy"][1], cohorts=metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core", action="store_true", help="compile and replay using the installed shared core")
    p.add_argument("--fixture", nargs=2, metavar=("COHORT", "INDEX"),
                   help="print a prediction input for one archived row, without scoring")
    p.add_argument("--predict", type=Path, help="run a single wrapped policy input without reading grade sidecars")
    args = p.parse_args()
    if args.fixture:
        cohort, number = args.fixture
        if cohort not in ("development26", "physics12", "physics3") or not number.isdecimal():
            p.error("use a known cohort and a zero-based index")
        lines = (ROOT / "fixtures" / (cohort + ".jsonl")).read_text().splitlines()
        if int(number) >= len(lines):
            p.error("index outside the cohort")
        print(lines[int(number)])
    elif args.predict:
        value, _ = runner("policy", args.core)(load_json(args.predict))
        print(json.dumps({"value": value}, ensure_ascii=False))
    else:
        print(json.dumps(verify(args.core), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
