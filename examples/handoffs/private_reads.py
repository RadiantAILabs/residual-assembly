"""Deployment bindings for the stock address and authenticated joint-receiver ports."""

from dataclasses import replace
from pathlib import Path

import torch

from residual_assembly.backends.qwen35.search_prompts import decode, stage_prompt
from residual_assembly.compiler import compile_program
from residual_assembly.runtime.handoffs import Projection
from residual_assembly.runtime.native_program import execute


HERE = Path(__file__).resolve().parent


def address_handler(question=None):
    """Ask a retrieval question on the eligible notes, then let the value reader continue."""
    program = compile_program(HERE / "read-address.ra")

    def choose(edge):
        if (edge.frame.target, edge.frame.op, edge.phase) != ("qwen.search", "read_address", "before"):
            return
        engine = edge.frame.artifacts["engine"]

        def inputs(e):
            packet = e.frame.request
            notes = {k: packet["notes"][k] for k in e.details["eligible"]}
            query = question or packet.get("question")
            prompt = stage_prompt(query, "Which note answers the question?", notes=notes) if query else e.details["prompt"]
            return engine.tok(prompt, add_special_tokens=False, return_tensors="pt").to(engine.model.device)

        def eligible_label(e, output):
            token = int(output.logits[0, -1].argmax())
            label = decode(engine, [token]).strip()
            return label if label in e.details["eligible"] else None

        result = execute(program, engine.model, {}, request=edge,
                         projections={"retrieval_inputs": inputs, "eligible_label": eligible_label})
        label = result.artifacts["address"]
        if label is not None:
            return Projection(label)

    return choose


def donor_handler():
    """Check each authenticated row against the resident vocabulary head before joint decoding."""
    program = compile_program(HERE / "check-donors.ra")

    def verify(edge):
        if (edge.frame.target, edge.frame.op, edge.phase) != ("qwen.evidence", "joint_receiver", "before"):
            return
        engine = edge.frame.artifacts["engine"]

        def last_scalar_inputs(e):
            jobs = e.frame.artifacts["jobs"]
            ids = []
            for row in e.value:
                origin = row.origin
                job = (jobs["fields"][origin.role] if origin.kind == "field"
                       else jobs["quotes"][origin.role][origin.index])
                ids.append([job["prompt_ids"][-1]])
            return {"input_ids": torch.tensor(ids, device=engine.model.device)}

        def donated_rows(e):
            states = torch.stack([row.state for row in e.value]).unsqueeze(1)

            def final_norm(module, args, output):
                if (output.shape, output.device, output.dtype) != (states.shape, states.device, states.dtype):
                    raise ValueError("Donor rows do not match the native verification batch")
                return states

            return {"final_norm": final_norm}

        def verified_rows(e, output):
            ids = output.logits[:, -1].argmax(dim=-1).tolist()
            if ids != [row.origin.first_token_id for row in e.value]:
                raise ValueError("The native vocabulary head disagrees with the issued donor")
            return tuple(replace(row, state=row.state.clone()) for row in e.value)

        result = execute(program, engine.model, {}, request=edge,
                         projections={"last_scalar_inputs": last_scalar_inputs, "verified_rows": verified_rows},
                         site_scopes={"donated_rows": donated_rows})
        return Projection(result.artifacts["donors"])

    return verify
