"""Host bindings for the data-only masks in forward-resume.json."""

import json

from residual_assembly.runtime.native_program import Deployment


def prepare(engine, data):
    import torch

    packet = json.loads(data)
    inputs = {key: torch.tensor([packet[key]], device=engine.head.weight.device)
              for key in ("input_ids", "attention_mask")}
    return inputs, packet


def select_row(packet, hidden):
    import torch

    select = torch.as_tensor(packet["select"], device=hidden.device)
    if select.dtype != torch.bool or select.shape != hidden.shape[1:2] or select.sum() != 1:
        raise ValueError("select must mark exactly one prompt position")
    return hidden[:, select, :]


def borrow(donor):
    def replace_last(module, args, output):
        import torch

        return torch.cat((output[:, :-1], donor), dim=1)

    return {"final_norm": replace_last}


def deployment():
    return Deployment(prepare=prepare, projections={
        "last_hidden": lambda result: result.hidden_states[-1], "select_row": select_row,
        "best_id": lambda result: result.logits[0, -1].argmax().reshape(1),
    }, site_scopes={"borrow": borrow}, forward_kwargs={"scoped": {"logits_to_keep": 1}})
