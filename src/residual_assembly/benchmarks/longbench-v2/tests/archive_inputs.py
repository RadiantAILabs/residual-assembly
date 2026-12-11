"""Read authenticated pre-grading observations. Supply only bound, lower-level operands."""
from collections import Counter
from functools import cache
import gzip
import json
from pathlib import Path

from residual_assembly.policies._longbench.inputs import parts
from residual_assembly.policies._longbench.support import canonical, checkpoint, file_hash, need, sha, tokenizer

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE.parent / "receipts" / "archive-pins.json").read_bytes())


def pinned(path, expected):
    need(file_hash(path) == expected, "external archive artifact hash mismatch")
    return path


def signed(path, key):
    # Use OpenSSL's Ed25519 verifier even with minimal Python/Torch environments.
    import subprocess
    import tempfile
    doc = json.loads(path.read_bytes())
    need(set(doc) == {"payload", "ed25519"}, "signature envelope")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "public.der").write_bytes(bytes.fromhex("302a300506032b6570032100" + key.read_text().strip()))
        (root / "signature").write_bytes(bytes.fromhex(doc["ed25519"]))
        (root / "message").write_bytes(canonical(doc["payload"]))
        subprocess.run(["openssl", "pkeyutl", "-verify", "-rawin", "-pubin", "-keyform", "DER",
                        "-inkey", str(root / "public.der"), "-sigfile", str(root / "signature"),
                        "-in", str(root / "message")], check=True, capture_output=True)
    return doc["payload"]


def pilot_digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def native_rows(folder):
    shards = PINS["native_shards"]
    need(set(p.name for p in folder.glob("*.jsonl.gz")) == set(shards), "native shard inventory differs")
    for name in sorted(shards, key=lambda n: int(n.split("-")[0])):
        with gzip.open(pinned(folder / name, shards[name]), "rt") as stream:
            yield from map(json.loads, stream)


def original_native(row, obs, index):
    # Independently decode the generated token IDs; the scoring harness never supplies its chosen output.
    need(set(row) == {"prompt", "id", "benchmark"} and row["benchmark"] == "longbench2" and
         obs["id"] == row["id"] and obs["index"] == index and obs["arm"] == "ordinary" and
         obs["benchmark"] == row["benchmark"] and obs["model_manifest"] ==
         "a53e2ca5562b40bc8d428b44b3be556d84a3078e7e65d9a51c5bb31e265df8dd" and
         pilot_digest(row) == obs["public_sha256"] == obs["case_sha256"] and
         obs["reasoning_enabled"] is True and obs["hook"] is None and obs["stop"] == "eos",
         "native raw input binding")
    need(obs["settings"] == dict(seed=int(sha(row["id"].encode())[:8], 16), temperature=1.0,
                                 top_p=0.95, top_k=20, presence_penalty=1.5, max_new_tokens=32768),
         "native sampler binding")
    tok = tokenizer()
    chat = tok.apply_chat_template([{"role":"user", "content":row["prompt"]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(chat, add_special_tokens=False)
    need(sha(chat.encode()) == obs["prompt_sha256"] and pilot_digest(ids) == obs["input_ids_sha256"]
         and len(ids) == obs["input_tokens"], "native tokenizer binding")
    if index == 79:
        # In custody this original generated string is carried opaquely; never re-decode or render it.
        return obs["prediction"]
    generated = obs["token_ids"]
    need(generated and generated[-1] in (248044, 248046), "missing generated EOS")
    text = tok.decode(generated[:-1], skip_special_tokens=False)
    prediction = text.split("</think>", 1)[1].lstrip() if "</think>" in text else ""
    need(prediction == obs["prediction"], "native generation decode mismatch")
    return prediction


def game_inputs(path):
    from residual_assembly.policies._longbench.checkpoint import REVISION
    raw = json.loads(pinned(path, PINS["game"]).read_bytes())
    need(raw["checkpoint"] == REVISION and raw["core"] ==
         "451d407fccea849782c1986028b88c32bf1dd8e9a7774f155efeb92cdaf51754", "game source")
    reads = {}
    for trace in raw["bindings"].values():
        event = trace["trace"][0]
        s = event["selection"]
        reads[sha(event["prompt"].encode())] = dict(
            prefix=s["prefix"], suffixes=s["suffixes"], margins=[
                (c["label"], c["yes"] - c["no"]) for c in s["candidates"]],
            continuation=event["generations"][-1]["tokens"], token_ids=event["token_ids"])
    # Flatten only ungraded player-level model emissions, bound to their original document and request.
    sums = {}
    for rec in raw["items"].values():
        if "players" in rec:
            scope = (rec["source_sha256"], rec["question"], tuple(rec["choices"]))
            by_operand = sums.setdefault(scope, {})
            for entry in rec["players"].values():
                text = " ".join(map(str, entry["operands"]))
                tokens = entry["tokens"]
                need(by_operand.setdefault(text, tokens) == tokens, "ambiguous historical decimal emission")
    return reads, sums


def writer_inputs(folder):
    from physical_public import check_heads, unpack
    from residual_assembly.policies._longbench.checkpoint import MATRIX, REVISION
    key = pinned(folder / "followup.ed25519", PINS["qwen_public_key"])
    physical = signed(pinned(folder / "physical.signed.json", PINS["physical_signature"]), key)
    geometry = signed(pinned(folder / "geometry.signed.json", PINS["geometry_signature"]), key)
    head = json.loads(pinned(folder / "head.json", PINS["head"]).read_bytes())
    need(head["revision"] == REVISION and head["matrix_sha256"] == MATRIX, "posttrained head identity")
    check_heads(folder, head, physical)
    reads, views = {}, {}
    with (folder / "observed-heads.bf16").open("rb") as stream:
        for pair, geom in zip(physical["terminal_pairs"], geometry["geometry"]["pairs"], strict=True):
            need(pair["index"] == geom["index"], "physical/geometry order")
            for arm in ("scoped", "unscoped"):
                seen = pair["arms"][arm]
                view = geom["views"][arm]
                raw = stream.read((2560 + 248320) * 2)
                need(sha(raw) == seen["rows_sha256"] and
                     all(seen[k] == view[k] for k in ("positions", "prompt_sha256", "input_ids_sha256")),
                     "physical input binding")
                if arm == "unscoped":
                    scores = unpack(raw[5120 + 32*2 : 5120 + 36*2])
                    need(scores == [seen["scores"][k] for k in "ABCD"], "observed trained label order")
                    reads[(geom["original_document_sha256"], view["prompt_sha256"])] = (
                        view["input_ids_sha256"], scores)
            views[geom["original_document_sha256"]] = geom["views"]
    return reads, views


@cache
def replay_machine(path):
    from residual_assembly.backends.qwen35.record_runtime import RecordMachine
    from residual_assembly.policies._longbench.support import observations
    class Codec:
        tok = tokenizer()
        def encode(self, text):
            return self.tok.encode(text, add_special_tokens=False)
    class IntegerReplay(RecordMachine):
        def emit(self, text, writes):
            provider = observations.get()
            tokens = provider.decimal_inputs[text]
            provider.calls["decimal_emissions"] += 1
            return dict(text=self.engine.tok.decode(tokens), tokens=tokens, write_ids=writes.tolist())
    return IntegerReplay(Codec())


class ArchivePorts:
    """Scope observations to this row, then bind each consumed call to its actual operands."""
    def __init__(self, row, native, game, writer):
        self.prompt_sha = sha(row["prompt"].encode())
        doc, q, choices = parts(row["prompt"])
        self.doc_sha = sha(doc.encode())
        self.prediction = native
        self.reads, sums = game
        self.decimal_inputs = sums.get((self.doc_sha, q.strip(), tuple(c.strip() for c in choices)), {})
        self.projections = writer
        self.calls = Counter()

    def native(self, raw):
        need(sha(raw.encode()) == self.prompt_sha, "native observation input mismatch")
        self.calls["native_reads"] += 1
        return self.prediction

    def read(self, raw, notes, mode, eligible, scorer, *, value_limit):
        record = self.reads[sha(raw.encode())]
        need(mode == "relation" and value_limit == 40 and
             scorer == (record["prefix"], record["suffixes"]) and
             list(eligible) == list(notes) == [k for k, _ in record["margins"]],
             "measure input differs from archived relation read")
        best, _ = max(record["margins"], key=lambda kv: kv[1])
        tok = tokenizer()
        address = tok.encode(" " + best, add_special_tokens=False)
        ids = address + record["continuation"]
        need(len(address) == 1 and ids == record["token_ids"], "measure generation binding")
        self.calls["measure_reads"] += 1
        return dict(first_raw=tok.decode(address), raw_text=tok.decode(ids), token_ids=ids)

    def machine(self):
        return replay_machine(checkpoint())

    def scores(self, raw):
        digest, scores = self.projections[(self.doc_sha, sha(raw.encode()))]
        ids = tokenizer().encode(raw, add_special_tokens=False)
        need(sha(canonical(ids)) == digest, "writer token binding")
        self.calls["trained_head_reads"] += 1
        return scores
