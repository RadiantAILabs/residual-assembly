#!/usr/bin/env python3
"""Replay authenticated lower-stage operands. Print only aggregate counts and digests."""
import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import sys

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._ruler.adapters import load_tokenizer, using_provider
from residual_assembly.policies._ruler.checkpoint import MANIFEST
from residual_assembly.policies._ruler.fwe import require
from residual_assembly.policies._ruler.requests import TASKS, canonical, digest

HERE = Path(__file__).resolve().parent
COPY_SHA = "a1cf23fd6102d4c156be4274e50088ca1eba1d9c6b5a2ac0b39f38c86261a1b7"
PRODUCER = "4367869dba453e6a496fa6ea0100a14fc35fecbe138c71063f4ec3c76a647cda"
SUITE_SHA = "9bca438e0e3fb9e427eb80ededc5bb2f47db1d931fe388730a6ee378dc9703cd"
# The deployed score-panel.py in this shard predates the added tokenizer-EOS stop.
LEGACY_SHARD = "ddc0bff2d63380d7a8cdf00d0a1744d3b6f79740db5b87fdb5843923f727658e"
COPY_INPUT = "468106723554120811cb4bd8c03eeece5fd41214e42f4107ece2aa0ed2555941"
COPY_PREFIX = "9a72271c5762c96d9adbf480f21e621c5855e48cc029605c1c422135c4db7a92"


def verify_file(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Hash mismatch: {path.name}")


@dataclass
class PhysicalTape:
    observed: dict
    register: dict
    native_sha256: str
    disk_rows: dict


def physical_tape(path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    verify_file(path, COPY_SHA)
    envelope = json.loads(path.read_bytes())
    payload = envelope["payload"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PRODUCER)).verify(
        bytes.fromhex(envelope["ed25519"]), canonical(payload))
    require(payload["runtime"]["checkpoint"]["manifest_sha256"] == MANIFEST, "Copy checkpoint")
    source = payload["source"]
    rows = json.loads((HERE / "receipts/embedding-row-digests.json").read_bytes())
    return PhysicalTape(payload["observed"], source["register"], digest(source["answer_before"]),
                        {int(k): v for k, v in rows.items()})


def stage_records(paths, manifest):
    records = {}
    fields = ("token_ids", "input_tokens", "input_ids_sha256", "prompt_sha256", "settings", "stop",
              "public_sha256", "source_sha256", "ranges", "selected_documents", "hook", "arm")
    for name, path in paths:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                r = json.loads(line)
                require(r["model_manifest"] == MANIFEST and r["benchmark"] == "ruler64k"
                        and r["assistant_prefix"] is True and r["reasoning_enabled"] is False
                        and r["answer_channel"] == "final", "Generation identity")
                key = (r["task"], r["index"])
                require(key not in records and r["id"] == f"{key[0]}/{key[1]}", "Duplicate or mislabeled tape")
                records[key] = {k: r[k] for k in fields if k in r}
                records[key]["decoder"] = "model_eos" if manifest[name] == LEGACY_SHARD else "both_eos"
    return records


class ArchiveStages:
    def __init__(self, tokenizer, row, public, records, copy):
        self.tokenizer = tokenizer
        self.row_hash = digest(canonical(row))
        self.source_hash = digest(row["input"])
        self.prefix_hash = digest(row["answer_prefix"])
        self.public_hash = digest(canonical(public))
        self.records = records
        self.copy = copy
        self.calls = Counter()

    def tokens(self, request, prompt, ids, ranges):
        mode = request["kind"]
        r = self.records[mode]
        require(request["row_sha256"] == self.row_hash and digest(prompt) == r["prompt_sha256"]
                and len(ids) == r["input_tokens"] and digest(canonical(ids)) == r["input_ids_sha256"],
                "Rendered prompt or tokens differ")
        require(r["settings"] == dict(seed=request["seed"], temperature=0.7, top_p=0.8, top_k=20,
                                       presence_penalty=1.5, max_new_tokens=512), "Sampling operands")
        if mode == "top8":
            require(self.source_hash == r["source_sha256"] and r["arm"] == "automatic_reader"
                    and r["hook"] == dict(block=27, attention_odds_multiplier=4, decisions=1)
                    and r["ranges"] == ranges and request["documents"] == r["selected_documents"],
                    "Top-eight source, selection or attention ranges")
        else:
            require(self.public_hash == r["public_sha256"] and r["hook"] is None
                    and r["arm"] == "ordinary", "Native public input binding")
        eos = r["token_ids"][-1] in request["eos_ids"]
        require(r["stop"] == ("eos" if eos else "length"), "Generation stop mismatch")
        self.calls[mode] += 1
        return r["token_ids"]

    def observe_copy(self, ticket, spec):
        tape = self.copy
        require(ticket["row_sha256"] == self.row_hash and self.source_hash == COPY_INPUT
                and self.prefix_hash == COPY_PREFIX and tape.native_sha256 == ticket["native_sha256"]
                and ticket["card"]["source_bytes"] == tape.register["original_bytes"]
                and spec["span"] == tape.register["table_tokens"]
                and spec["ordinal"] == tape.register["ordinal"]
                and digest(spec["board"]) == tape.observed["board_sha256"], "Foreign copy receipt")
        self.calls["copy"] += 1
        return tape.observed

    def disk_row(self, token):
        return self.copy.disk_rows[token]


def replay(args):
    manifest = json.loads((HERE / "archive-files.json").read_bytes())
    for name, sha in manifest.items():
        verify_file(args.bench / name, sha)
    tok = load_tokenizer(args.tokenizer)
    copy = physical_tape(args.copy_receipt)
    plan = compile_program(HERE / "ruler.ra")
    answers, routes, counts, stages = {}, {}, Counter(), Counter()
    qa1_fallbacks = 0
    for task in TASKS:
        pub = f"incoming/ruler-gym-64k/public/{task}.jsonl.gz"
        require(pub in manifest, "Unpinned public shard")
        native = stage_records([(n, args.bench / n) for n in manifest if n.startswith(f"results/ruler-full/{task}/")], manifest)
        top8 = stage_records([(n, args.bench / n) for n in manifest if n.startswith("automatic-reader/receipts/")
                              and f"-{task.replace('_', '-')}-" in n], manifest)
        with gzip.open(args.bench / pub, "rb") as source:
            for line in source:
                public = json.loads(line)
                require(set(public) == {"index", "input", "answer_prefix"}, "Unexpected public fields")
                k = (task, public["index"])
                require(k not in answers, "Duplicate public input")
                # Historical IDs determine only the original RNG seed. IDs do not enter the policy.
                seed = int(digest(f"{task}/{k[1]}")[:8], 16)
                row = dict(task=task, input=public["input"], answer_prefix=public["answer_prefix"], seed=seed)
                records = {"native": native.pop(k)}
                row["native_decoder"] = records["native"]["decoder"]
                if task in ("qa_1", "qa_2"):
                    records["top8"] = top8.pop(k)
                source_stages = ArchiveStages(tok, row, public, records, copy)
                with using_provider(source_stages):
                    result = execute(plan, {"row": row})
                stages.update(source_stages.calls)
                taken = next(s["return"] for s in result["trace"] if s.get("taken"))
                route = {"corrected": "posttrained_occurrence_copy", "text": "top8", "native": "native"}[taken]
                qa1_fallbacks += int(task == "qa_1" and route == "native")
                routes[k] = route
                answers[k] = result["value"].encode("utf-8")
                counts[task] += 1
        require(not native and not top8 and counts[task] == 100, "Archive coverage")
        print(f"{task} {counts[task]} executed", file=sys.stderr, flush=True)

    # Open the historical final answers only after all policy executions have finished.
    verify_file(args.expected, SUITE_SHA)
    byte_matches = route_matches = 0
    ordered = hashlib.sha256()
    seen = set()
    with gzip.open(args.expected, "rb") as stream:
        for line in stream:
            r = json.loads(line)
            task, index = r["id"].rsplit("/", 1)
            k = (task, int(index))
            require(k not in seen and k in answers, "Foreign or duplicate oracle row")
            seen.add(k)
            expected = digest(r["prediction"])
            require(expected == r["prediction_sha256"] and len(r["prediction"].encode()) == r["prediction_bytes"],
                    "Historical answer integrity")
            require(answers[k] == r["prediction"].encode("utf-8") and r["route"] == routes[k], f"Different result at {r['id']}")
            if routes[k] == "posttrained_occurrence_copy":
                require(r["writer_receipt_sha256"] == COPY_SHA, "Different physical receipt")
            ordered.update(canonical([task, int(index), digest(answers[k]), routes[k]]) + b"\n")
            byte_matches += 1
            route_matches += 1
    require(seen == set(answers) and len(seen) == 1300, "Partial oracle coverage")
    return dict(output_byte_matches=byte_matches, route_matches=route_matches, tasks=dict(counts),
                stage_calls=dict(stages), output_routes=dict(Counter(routes.values())),
                ordered_output_and_route_sha256=ordered.hexdigest(),
                copy_projections_replayed=len(copy.observed["decisions"]), copy_receipt_sha256=COPY_SHA,
                expected_suite_sha256=SUITE_SHA, qa1_refusals_retaining_native=qa1_fallbacks,
                live_model_calls=0, skipped=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True, help="Root of the 76 pinned archive shards")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned local tokenizer/config directory")
    parser.add_argument("--copy-receipt", type=Path, required=True, help="Original signed physical observations")
    parser.add_argument("--expected", type=Path, required=True, help="Final suite for post-execution comparison")
    print(json.dumps(replay(parser.parse_args()), sort_keys=True, indent=2))
