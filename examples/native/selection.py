"""ra-run deployment for selection.ra and its application-specific packet."""

import json

from residual_assembly.runtime.native_program import Deployment


def prepare(engine, data):
    import torch

    packet = json.loads(data)
    ids = torch.tensor([packet["prefix_ids"]], dtype=torch.long, device=engine.head.weight.device)
    return {"input_ids": ids}, packet


def select_ids(packet, original, response):
    import torch

    prefix = original["input_ids"]
    selected = prefix[:, packet["keep"]]
    suffix = response.sequences[:, prefix.shape[1]:]
    return {"input_ids": torch.cat((selected, suffix), dim=1)}


def deployment():
    return Deployment(prepare=prepare, projections={"select_ids": select_ids})
