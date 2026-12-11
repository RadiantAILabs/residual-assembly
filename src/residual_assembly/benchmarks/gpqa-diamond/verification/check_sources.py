#!/usr/bin/env python3
"""Optional external-custody audit. Re-project model inputs, emit only equality counts."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from prepare import JOIN, canonical_sha, d, guard_receipts, load_json, native_receipt, parse, prepare, view_receipt
from verify import check_archive_seal, file_sha, require
from upstream.guard.bound_choice import bound_choice
from upstream.guard.condition import grounded_condition

# The recovered archival modules use flat imports relative to this fixed directory.
sys.path.insert(0, str(PACKAGE / "upstream/rank"))
from policy import decide as archive_decide

RANK_SHARDS = {
    "0-1": "acacb5203b6ca65286d78b82e33d42bccabbc38434247c1d87be96b6e1690e66",
    "1-26": "3485c0ee674cc9ac536f1738690c437e239fa8f5abdac9d9401fc83e11c6406c",
}
CALLS = {"forward": "bound-options", "reverse": "gpqa-order", "blind": "gpqa-prediction-long",
         "match": "gpqa-match-long"}


def checked(path, digest):
    require(file_sha(path) == digest, "Upstream receipt pin differs")
    return load_json(path)


def cases(cohort):
    rows = (PACKAGE / "fixtures" / (cohort + ".jsonl")).read_text().splitlines()
    refs = load_json(PACKAGE / "verification" / (cohort + ".provenance.json"))
    for line, ref in zip(rows, refs, strict=True):
        entry = json.loads(line)
        require(canonical_sha(entry) == ref["entry_sha256"], "Projection digest differs")
        yield entry["row"], ref


def legacy_guard(row, packet, calls, letters):
    mapping = dict(zip("BC", letters, strict=True))
    votes = []
    for role in ("forward", "reverse"):
        receipt = calls[role]["receipt"]
        vote = bound_choice("gpqa_diamond", receipt, packet, mapping, reverse=role == "reverse")
        votes.append(vote if grounded_condition(receipt, packet) else None)
    blind = calls["blind"]["receipt"]
    candidate = None
    if blind["status"] == "returned" and blind["value"].strip() and calls["match"]:
        rec = calls["match"]["receipt"]
        if rec["status"] == "returned":
            (ref,) = rec["value"]["sources"]
            address = ref["address"]
            field = rec["artifacts"]["proposal"]
            require(field["address"] == address and field["source_text"] == packet["notes"][address],
                    "Legacy match source differs")
            candidate = mapping[address]
    independent = [d.forward_vote(row, letters), d.reverse_vote(row, letters)]
    require(independent == [v or "" for v in votes] and (candidate or "") ==
            d.match_prediction(row, d.blind_prediction(row), letters), "Historical guard substage differs")
    return candidate if candidate and votes == [candidate, candidate] else d.native_letter(row)


def legacy_rank(row, read, incumbent):
    panel = d.rank_rotations(row)
    current = (d.common_second(panel) if d.repeats_incumbent(panel, incumbent) else "") or None
    require(current == archive_decide(read["views"], incumbent), "Recovered original rank expression differs")


def development(bench, overnight):
    choice = bench / "choice-reader"
    views = {}
    for shard, h in RANK_SHARDS.items():
        path = choice / "receipts" / ("choice-c1357699f3-gpqa-diamond-" + shard + ".jsonl.gz")
        require(file_sha(path) == h, "Original rank shard differs")
        with gzip.open(path, "rb") as f:
            for line in f:
                read = json.loads(line)
                require(read["id"] not in views, "Duplicate rank receipt")
                views[read["id"]] = read, h
    inv = checked(overnight / "coverage/study/inventory/gpqa26.json",
                  "108c1f77e4d50d5e226ff66ce28201740a9b21e574bc31165a384c066191716f")["rows"]
    originals = list(cases("development26"))
    for (row, ref), meta in zip(originals, inv, strict=True):
        v, shard = views[ref["id"]]
        path = bench / "results/secondary-full/raw/gpqa_diamond" / ref["native_shard"]
        require(file_sha(path) == ref["native_shard_sha256"], "Native shard differs")
        with gzip.open(path, "rb") as f:
            line = next(line for i, line in enumerate(f) if i == ref["native_line"])
        require(hashlib.sha256(line).hexdigest() == ref["native_line_sha256"], "Native source member differs")
        n = json.loads(line)
        require(n["case_sha256"] == meta["case_sha256"] and
                canonical_sha(n["token_ids"]) == ref["native_token_ids_sha256"] and
                n["index"] == v["index"] == ref["index"] == meta["index"] and n["id"] == meta["id"] == ref["id"]
                and v["source_sha256"] == row["source_sha256"] == meta["prompt_utf8_sha256"]
                and v["model_manifest"] == row["model_manifest"] and shard == ref["rank_shard_sha256"]
                and view_receipt(v) == row["views"] and native_receipt(n) == row["native"], "Readings differ")
        layout = "four_options" if v["views"] else "unparsed"
        require(layout == row["layout"], "Source parse status differs")
        incumbent = d.native_letter(row)
        pair = d.candidate_pair(row, incumbent)
        if pair:
            calls = {}
            for role, lane in CALLS.items():
                pins = ref["search"][role]
                suffix = f"gpqa_diamond-{ref['index']:03}.json"
                run = choice / lane / "runs" / pins["run"]
                calls[role] = dict(packet=checked(run / "inputs" / suffix, pins["packet_sha256"]),
                                   receipt=checked(run / "receipts" / suffix, pins["receipt_sha256"]))
            packet = calls["forward"]["packet"]
            require(packet["id"] == ref["id"] and all(packet["notes"][a].startswith(f"Proposed option {l}. ")
                    for a, l in zip("BC", pair, strict=True)), "Candidate mapping differs")
            require(guard_receipts(packet, calls) == row["guard"], "Guard projection differs")
            incumbent = legacy_guard(row, packet, calls, pair)
        else:
            require(row["guard"] is None and not ref["search"], "Unexpected search receipt")
        legacy_rank(row, v, incumbent)
    return len(originals)


def physics(cohort, overnight):
    rank = cohort == "physics12"
    lane = overnight / ("gpqa_broad_transfer" if rank else "gpqa_execute")
    source = (lane if rank else overnight / "gpqa_physics") / "study/inputs/prospective.json"
    feed = load_json(source)
    for (row, ref), question in zip(cases(cohort), feed, strict=True):
        name = ref["id"].split("/")[1] + ".json"
        n = checked(lane / "run/parents/native" / name, ref["native_file_sha256"])
        pair = checked(lane / "run/decisions/pair" / name, ref["search_container_sha256"])
        case = dict(id=question["id"], benchmark="gpqa_diamond", prompt=question["prompt"])
        require(n["id"] == pair["id"] == ref["id"] == case["id"] and canonical_sha(case) == n["case_sha256"]
                and pair["parent"] == ref["native_file_sha256"] and native_receipt(n) == row["native"]
                and canonical_sha(n["token_ids"]) == ref["native_token_ids_sha256"]
                and d.text_sha(case["prompt"]) == row["source_sha256"], "Physics parent differs")
        parsed = parse("gpqa_diamond", case["prompt"])
        require(row["layout"] == ("four_options" if parsed else "unparsed"), "Physics option layout differs")
        incumbent = d.native_letter(row)
        letters = d.candidate_pair(row, incumbent)
        calls = None
        if letters:
            q, options, _ = parsed
            notes = {a: f"Proposed option {l}. {options[d.LETTERS.index(l)]}" for a, l in zip("BC", letters, strict=True)}
            packet = dict(id=n["id"], question=q, notes=notes)
            old = pair["old"]
            calls = {role: dict(packet=packet, receipt=rec)
                     for role, rec in zip(("forward", "reverse"), old["orders"], strict=True)}
            calls["blind"] = dict(packet=dict(packet, notes={"A": q}), receipt=old["blind"])
            calls["match"] = None
            if "match" in old:
                calls["match"] = dict(packet=dict(packet, question=q + JOIN + old["blind"]["value"]), receipt=old["match"])
            require(guard_receipts(packet, calls) == row["guard"], "Embedded physics guard differs")
            incumbent = legacy_guard(row, packet, calls, letters)
        else:
            require(row["guard"] is None, "Unexpected physics guard")
        if rank:
            read = checked(overnight / "gpqa_rank_transfer/run/views" / f"{ref['index']:02}.json",
                           ref["rank_receipt_sha256"])
            require(read["id"] == ref["id"] and read["source_sha256"] == row["source_sha256"]
                    and read["model_manifest"] == row["model_manifest"] and view_receipt(read) == row["views"],
                    "Physics views differ")
            legacy_rank(row, read, incumbent)
            require(prepare(dict(case=case, native=n, rotations=read, search=calls), opaque=True, rotation_sha256=canonical_sha(read)) == {"row": row},
                    "Full physics input adapter differs")
        else:
            require(row["views"] is None, "Unmeasured rank cohort")
    return len(feed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", required=True, type=Path)
    parser.add_argument("--overnight", required=True, type=Path)
    args = parser.parse_args()
    check_archive_seal()
    print(json.dumps(dict(development26=development(args.benchmarks, args.overnight),
                          physics12=physics("physics12", args.overnight), physics3=physics("physics3", args.overnight))))


if __name__ == "__main__":
    main()
