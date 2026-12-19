"""Run the compiled claim proposer between search evidence selection and checking."""

import argparse
import json
from pathlib import Path

from residual_assembly.backends.qwen35 import search
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.handoffs import Projection, handoffs
from residual_assembly.runtime.native_program import execute as compose


HERE = Path(__file__).resolve().parent


def claim_handler(proposals=None):
    """Return a deployment callback for ra-run --handoff check_read:claim_handler."""
    proposer = compile_program(HERE / "propose-claim.ra")

    def propose(edge):
        if (edge.frame.target, edge.frame.op, edge.phase) != ("qwen.search", "check_claim", "before"):
            return None
        engine = edge.frame.engine
        if engine is None:
            raise ValueError("The claim proposer requires a search reader with a resident Qwen engine")

        def claim_inputs(original, evidence):
            sources = [w["text"] for w in evidence["handoff"]["witnesses"]]
            data = json.dumps(dict(question=original["question"], evidence=sources), ensure_ascii=False)
            prompt = data + "\nAnswer the question as one short factual statement.\nStatement:"
            return engine.tok(prompt, add_special_tokens=False, return_tensors="pt").to(engine.model.device)

        def claim_text(ids):
            return engine.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

        result = compose(proposer, engine.model, {}, request=edge, projections={
            "original_request": lambda e: e.frame.request,
            "selected_evidence": lambda e: e.details,
            "claim_inputs": claim_inputs,
            "claim_text": claim_text,
        })
        claim = result.artifacts["claim"]
        if proposals is not None:
            proposals.append(dict(claim=claim, steps=result.steps))
        return Projection(claim) if claim else None

    return propose


def run(packet, reader, *, evidence_ops=None):
    search_plan = compile_program(HERE / "check-read.ra")
    proposals = []
    with handoffs(claim_handler(proposals), name="propose_claim") as projections:
        result = search.execute(search_plan, packet, reader, evidence_ops=evidence_ops)
    return dict(search=result, proposals=proposals, projections=projections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", type=Path, default=HERE / "lamp.json")
    args = parser.parse_args()
    from residual_assembly.backends.qwen35.engine import Engine
    from residual_assembly.backends.qwen35.search_native import NativeSearch

    packet = json.loads(args.prompt_file.read_text(encoding="utf-8"))
    print(json.dumps(run(packet, NativeSearch(Engine(args.model))), ensure_ascii=False))


if __name__ == "__main__":
    main()
