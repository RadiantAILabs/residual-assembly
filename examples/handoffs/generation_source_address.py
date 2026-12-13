"""Let a registered native forward select the first transfer read's source position."""

from pathlib import Path

import torch

from residual_assembly.compiler import compile_program
from residual_assembly.runtime.handoffs import Projection, handoffs
from residual_assembly.runtime.native_program import execute

HERE = Path(__file__).resolve().parent


def source_inputs(edge):
    artifacts = edge.frame.artifacts
    return dict(input_ids=torch.tensor([artifacts["prompt_ids"]], device=artifacts["engine"].head.weight.device))


def best_source(edge, output):
    artifacts = edge.frame.artifacts
    slots = artifacts["source_slots"]
    ids = [artifacts["prompt_ids"][p] for p in slots]
    return slots[int(output.logits[0, -1, ids].argmax())]


def address_handler(program):
    def handle(edge):
        if (edge.frame.target, edge.frame.op, edge.phase, edge.frame.pc) == ("qwen.generate", "address", "after", 0):
            result = execute(program, edge.frame.artifacts["model"], {}, request=edge,
                             projections={"source_inputs": source_inputs, "best_source": best_source})
            return Projection(result.artifacts["position"])
    return handle


def run(engine, prompt, *, sites=None):
    from residual_assembly.backends.qwen35.transfer_runtime import execute_prompt

    outer = compile_program(HERE.parent / "read-backwards.ra")
    native = compile_program(HERE / "generation-source-address.ra")
    with handoffs(address_handler(native), name="native_source") as receipts:
        stream = execute_prompt(engine, outer, prompt, sites=sites)
    return stream, receipts
