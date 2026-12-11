"""Project label-free portable rows and low-level records from checksum-pinned sources."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess

from residual_assembly.policies._longmem import operations as ops
from residual_assembly.policies._longmem.util import digest, sha, require

from replay import prompt_key


PINS = json.loads(Path(__file__).parents[1].joinpath("source-pins.json").read_text())
SCALAR = "temporal-reader/historical-scalar/runs/6ed00f87c711a995d7038b22a9a8b85201aca3f91f83635baa6a272ec647dff3"
GEN = "memory_empty/study/empty-run/generation.json"
MANIFEST = "memory/study/incumbent.tsv"


class Sources:
    def __init__(self, pilot, overnight):
        self.roots = {"pilot": pilot, "overnight": overnight}

    def read(self, root, name):
        data = self.roots[root].joinpath(name).read_bytes()
        require(sha(data) == PINS[root][name], f"Source pin mismatch: {name}")
        return data

    def json(self, root, name):
        return json.loads(self.read(root, name))


def oracle_rows(src):
    # The raw Oracle includes grading attributes. Only these public leaves leave the projector.
    query = '''.[] | {question, question_id, question_date, haystack_dates,
                        haystack_sessions: [.haystack_sessions[] | map({role, content})]}'''
    data = src.read("pilot", "incoming/longmemeval_oracle.json")
    safe = subprocess.run(["jq", "-c", query], input=data, stdout=subprocess.PIPE, check=True).stdout
    return [json.loads(line) for line in safe.split(b"\n") if line]


def shards(src):
    manifest = csv.DictReader(io.StringIO(src.read("overnight", MANIFEST).decode()), delimiter="\t")
    for item in manifest:
        if item["kind"] != "native_gzip":
            continue
        first, end = map(int, item["member"].split("-"))
        path = src.roots["pilot"] / "results/context-full/raw/longmemeval" / (item["member"] + ".jsonl.gz")
        data = path.read_bytes()
        require(sha(data) == item["sha256"], "Native shard pin mismatch")
        records = list(map(json.loads, gzip.decompress(data).splitlines()))
        require(len(records) == end-first, "Shard row count mismatch")
        for i, rec in enumerate(records, first):
            require(rec["index"] == i, "Native physical row order mismatch")
            yield i, rec


def native_rows(src, tok):
    public = [json.loads(line) for line in gzip.decompress(
        src.read("pilot", "incoming/context-full/longmemeval.jsonl.gz")).splitlines()]
    oracle = oracle_rows(src)
    seen = set()
    for i, rec in shards(src):
        row = oracle[i].copy()
        uid = "longmemeval/" + row.pop("question_id")
        # The historical sampler used the first four bytes of the ID hash solely as its seed.
        seed = int.from_bytes(hashlib.sha256(uid.encode()).digest()[:4], "big")
        row["seed"] = seed
        source = ops.oracle(row)
        frozen = dict(id=uid, benchmark="longmemeval", prompt=source["prompt"])
        require(i not in seen and frozen == public[i] and rec["id"] == uid and
                digest(frozen) == rec["public_sha256"] == rec["case_sha256"], "Oracle/native identity differs")
        seen.add(i)
        require(rec["settings"] == dict(seed=seed, temperature=1.0, top_p=0.95, top_k=20,
                presence_penalty=1.5, max_new_tokens=32768) and rec["hook"] is None and
                rec["arm"] == "ordinary" and rec["reasoning_enabled"] is True and rec["history_condition"] == "oracle"
                and rec["model_manifest"] == PINS["pilot"]["release/posttrained-files.sha256"],
                "Native provenance differs")
        prompt = tok.apply_chat_template([{"role": "user", "content": source["prompt"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        ids = tok.encode(prompt, add_special_tokens=False)
        require(prompt_key(prompt) == rec["prompt_sha256"] and digest(ids) == rec["input_ids_sha256"]
                and len(ids) == rec["input_tokens"], "Native prompt or token input differs")
        tokens = rec["token_ids"]
        require(tok.decode(tokens, skip_special_tokens=False) == rec["raw_generation"] and
                rec["stop"] == "eos" and tokens[-1] == tok.eos_token_id, "Archived native token stream differs")
        decoded = tok.decode(tokens[:-1], skip_special_tokens=False)
        row["native_stream"] = dict(input_sha256=ops.native_binding(source), decoded=decoded)
        yield i, row
    require(len(oracle) == len(public) == len(seen) == 500, "Native archive coverage differs")


def model_records(src, tok):
    from residual_assembly.backends.qwen35.search_claim import LABELS
    packets = {}
    for item in src.json("pilot", SCALAR + "/inputs/manifest.json"):
        packet = src.json("pilot", f"{SCALAR}/inputs/{item['path']}")
        receipt = src.json("pilot", f"{SCALAR}/receipts/{item['path']}")
        require(packet.pop("id") == receipt["id"] == item["id"], "Scalar packet provenance differs")
        grounds = {}
        for event in receipt["trace"]:
            if event["op"] in ("read", "ground"):
                tokens = event["token_ids"]
                require(tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        == event["raw_text"], "Historical field token decode differs")
            if event["op"] == "ground":
                grounds[prompt_key(event["prompt"])] = tokens
            if event["op"] == "read":
                s = event["selection"]
                relation = dict(prompt=prompt_key(event["prompt"]), scorer=digest([s["prefix"], s["suffixes"]]),
                    tokens=tokens, logits={c["label"]: [c["yes"], c["no"]] for c in s["candidates"]})
            if event["op"] == "check":
                check, = event["reads"]
                require(set(check["scores"]) == set(LABELS), "Incomplete scalar check logits")
                claim = dict(encoded=digest(tok.encode(check["prompt"], add_special_tokens=False)),
                             scores=check["scores"], label_ids=check["label_ids"])
        key = digest(packet)
        require(key not in packets, "Duplicate scalar packet")
        packets[key] = dict(grounds=grounds, relation=relation, claim=claim)
    r, = src.json("overnight", GEN)["attempts"]
    keys = ("packet_sha256", "read_status", "address", "read_prompt_sha256", "read_tokens", "read_stops",
            "read_prefill_tokens", "address_lead", "read_value_sha256", "check_sha256", "check_prefill_tokens", "scores")
    current = {key: r[key] for key in keys}
    c = r["citation"]
    current.update(source=[c["session"], c["turn"], c["role"]], source_sha256=c["source_sha256"],
                   binding=c["read_binding"])
    return packets, current
