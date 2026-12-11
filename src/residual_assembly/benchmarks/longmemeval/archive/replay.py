"""Read-only adapter for recorded intermediate model observations. No model forwards."""
from collections import Counter
from types import SimpleNamespace

from residual_assembly.backends.qwen35.search_claim import CHECK, evidence_prompt
from residual_assembly.backends.qwen35.search_evidence import _collect
from residual_assembly.backends.qwen35.search_prompts import stage_prompt
from residual_assembly.policies._longmem import operations as ops
from residual_assembly.policies._longmem.util import digest, require, sha


def prompt_key(text):
    return sha(text.encode())


def take(mapping, key, what):
    if key not in mapping:
        raise ValueError(f"No input-bound archival {what} for this request")
    return mapping[key]


class ScalarTape:
    """Supply recorded generation IDs and three projected logits to the original interpreter."""

    def __init__(self, tok, records):
        self.tok = tok
        self.engine = self
        self.body = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=262144))
        self.records = records
        self.calls = Counter()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def emission(self, tokens):
        def decode(ids):
            return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return dict(raw_text=decode(tokens), first_raw=decode(tokens[:1]))

    def ground(self, prompt):
        self.calls["grounds"] += 1
        return self.emission(take(self.records["grounds"], prompt_key(prompt), "ground tokens"))

    def read(self, prompt, notes, mode, eligible, scorer, *, value_limit):
        self.calls["relation_reads"] += 1
        r = self.records["relation"]
        require(mode == "relation" and value_limit == 48 and r["prompt"] == prompt_key(prompt)
                and r["scorer"] == digest(scorer) and list(notes) == eligible == list(r["logits"]),
                "Historical relation operands differ")
        ranked = sorted(eligible, key=lambda k: r["logits"][k][0] - r["logits"][k][1], reverse=True)
        margins = [r["logits"][k][0] - r["logits"][k][1] for k in ranked]
        emitted = self.emission(r["tokens"])
        require(emitted["first_raw"].strip() == ranked[0], "Address token differs from ranking")
        return dict(**emitted, selection=dict(address=ranked[0], lead_over_runner_up=margins[0]-margins[1]))

    def read_logits(self, ids):
        self.calls["scalar_claims"] += 1
        record = self.records["claim"]
        require(len(ids) == 1 and digest(ids[0]) == record["encoded"], "Scalar claim token input differs")
        return [{token: record["scores"][name] for name, token in record["label_ids"].items()}]


class RecordedSearch:
    """The historical NativeSearch and engine expose different read methods."""
    def __init__(self, tape):
        self.ground, self.read = tape.ground, tape.read
        self.engine = SimpleNamespace(tok=tape.tok, body=tape.body, encode=tape.encode, read=tape.read_logits)


class ArchiveReads:
    def __init__(self, tok, scalar, current):
        self.tok, self.scalar, self.current = tok, scalar, current
        self.calls = Counter()

    def generate_native(self, prompt, seed):
        raise ValueError("Missing input-bound native token receipt")

    def search(self, name, packet):
        require(name == "historical-scalar.ra", "Unexpected archive program")
        records = take(self.scalar, digest(packet), "scalar packet")
        tape = ScalarTape(self.tok, records)
        result = ops.run_search(name, packet, RecordedSearch(tape))
        self.calls.update(tape.calls)
        self.calls["historical_scalar"] += 1
        return result

    def user_read(self, packet, users):
        # The sealed run retained the parsed field commitment and source offsets, not address logits or raw IDs.
        r = self.current
        require(digest([packet["question"], users]) == r["packet_sha256"], "Empty-reader packet differs")
        relation = ops.program("user-span.ra")["search_steps"][0]["question"]
        prompt = stage_prompt(packet["question"], relation, notes=packet["notes"])
        require(prompt_key(prompt) == r["read_prompt_sha256"] and
                len(self.tok.encode(prompt, add_special_tokens=False)) == r["read_prefill_tokens"],
                "Empty-reader prompt differs")
        require(r["read_status"] == "ok" and r["read_stops"] == ["budget", "EOS"]
                and r["read_tokens"][0] == 1 and 0 < r["read_tokens"][1] <= 40, "Incomplete sparse read")
        address = r["address"]
        s, t, _, body = users[list(packet["notes"]).index(address)]
        require([s, t, "user"] == r["source"] and prompt_key(body) == r["source_sha256"],
                "Original user address, role or body differs")
        a, b = r["binding"]["phrase_chars"]
        require(0 <= a < b <= len(body), "Invalid sparse read coordinates")
        field = body[a:b] + ("." if r["binding"]["period"] else "")
        require(prompt_key(field) == r["read_value_sha256"], "Parsed model field differs")
        artifact = dict(name="fact", address=address, source_text=body, value=field)
        _collect(self.tok, packet, [(artifact, False)])
        self.calls["empty_reads"] += 1
        return dict(status="returned", address=address, value=field, lead=r["address_lead"])

    def claim_scores(self, claim, history):
        r = self.current
        prompt = evidence_prompt(CHECK, dict(evidence=history, claim=claim))
        require(prompt_key(prompt) == r["check_sha256"] and
                len(self.tok.encode(prompt, add_special_tokens=False)) == r["check_prefill_tokens"],
                "Current-value check differs")
        self.calls["empty_claims"] += 1
        return r["scores"]
