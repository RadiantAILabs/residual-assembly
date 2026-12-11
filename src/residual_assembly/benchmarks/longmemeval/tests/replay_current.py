#!/usr/bin/env python3
"""Replay the two hash-bound model observations from the public live CPU fixture."""
import json
from pathlib import Path

from residual_assembly.backends.qwen35.search_claim import CHECK, evidence_prompt
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longmem import operations as ops
from residual_assembly.policies._longmem.util import digest, require, sha


HERE = Path(__file__).resolve().parent


class PublicRead:
    def __init__(self, record):
        self.record = record

    def user_read(self, packet, users):
        read = self.record["read"]
        require(digest([packet, users]) == read["input_sha256"], "Public read input mismatch")
        return {key: read[key] for key in ("value", "status", "lead", "address")}

    def claim_scores(self, claim, history):
        prompt = evidence_prompt(CHECK, dict(evidence=history, claim=claim))
        require(sha(prompt.encode()) == self.record["claim"]["prompt_sha256"], "Public claim mismatch")
        return self.record["claim"]["scores"]


def run():
    config = compile_program(HERE.parent / "longmem.ra")
    row = json.loads((HERE / "current.json").read_bytes())
    record = json.loads((HERE / "current-read.json").read_bytes())
    with ops.supplied_reads(PublicRead(record)):
        return execute(config, row)["value"]


if __name__ == "__main__":
    print(json.dumps({"value": run()}))
