#!/usr/bin/env python3
"""Run the three authored integration fixtures against the pinned local Qwen reader."""
import argparse
import json
from pathlib import Path

from residual_assembly.backends.qwen35.search_claim import CHECK, evidence_prompt
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.policy import execute
from residual_assembly.policies._longmem import operations as ops
from residual_assembly.policies._longmem.live import REVISION, local
from residual_assembly.policies._longmem.util import digest, require, sha

HERE = Path(__file__).resolve().parent


class Capture:
    def __init__(self, reader):
        self.reader = reader
        self.records = {}

    def search(self, name, packet):
        return self.reader.search(name, packet)

    def user_read(self, packet, users):
        result = self.reader.user_read(packet, users)
        self.records["read"] = dict(input_sha256=digest([packet, users]), **{
            k: result[k] for k in ("status", "address", "lead", "value")
        })
        return result

    def claim_scores(self, claim, history):
        scores = self.reader.claim_scores(claim, history)
        prompt = evidence_prompt(CHECK, dict(evidence=history, claim=claim))
        self.records["claim"] = dict(prompt_sha256=sha(prompt.encode()), scores=scores)
        return scores


def main():
    import torch
    import transformers
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--emit-current-read", type=Path, help="Optional new file for the authored two-stage receipt")
    args = parser.parse_args()
    config = compile_program(HERE.parent / "longmem.ra")
    results = {}
    for name, expected in (("historical", "8 pounds"), ("ambiguous", ""), ("current", "8 pounds")):
        path = HERE / (name + ".json")
        capture = Capture(local(args.model.resolve()))
        with ops.supplied_reads(capture):
            result = execute(config, json.loads(path.read_bytes()), full_trace=True)
        require(result["value"] == expected, "Fresh response differed on " + name)
        calls = [s["call"] for s in result["trace"] if "call" in s]
        lets = {s["let"]: s["value"] for s in result["trace"] if "let" in s}
        if name == "historical":
            require("native_generation" not in calls and lets["admissible"], "Expected guarded historical return")
        elif name == "ambiguous":
            require("user_read" in calls and "current_value_check" not in calls, "Expected witness deferral")
        else:
            require(lets["supported"] and lets["citation"]["turn"] == 2, "Current source acceptance")
            if args.emit_current_read:
                with args.emit_current_read.open("x") as f:
                    json.dump(capture.records, f, sort_keys=True, indent=2, allow_nan=False)
                    f.write("\n")
        results[name] = dict(value=result["value"], fixture_sha256=sha(path.read_bytes()), calls=calls,
                             field=lets["field"] or lets["read"], citation=lets.get("citation"),
                             claim_logits=lets.get("logits"))
    print(json.dumps(dict(checkpoint=REVISION, torch=str(torch.__version__), transformers=transformers.__version__,
        device="cpu", precision="BF16", threads=torch.get_num_threads(), torch_native_cuda_available=torch.cuda.is_available(),
        native_forwards=0, scalar_programs=1, user_read_programs=2, current_claims=1, results=results), indent=2))


if __name__ == "__main__":
    main()
