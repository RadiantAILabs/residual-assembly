"""Passive tensor storage for routed memory reads, writes, and clears."""

import torch


def validate_memory_inputs(bank, payload, capacity, width):
    expected_shape = (capacity, width + 1)
    if bank.shape != expected_shape or bank.dtype != torch.float32 or bank.device.type != "cpu":
        raise ValueError(f"Expected a CPU float32 bank with shape {expected_shape}")
    if payload.shape != (width,) or payload.dtype != torch.float32 or payload.device.type != "cpu":
        raise ValueError(f"Expected a CPU float32 payload of width {width}")
    if not torch.isfinite(payload).all() or not torch.isfinite(bank).all():
        raise ValueError("Memory contains a non-finite value")


def apply_routed_memory(bank, payload, empty, slot, instruction):
    """Apply Qwen's slot and instruction weights to a validated bank.

    Read selects the existing row, write selects the payload with presence set,
    and clear selects the supplied empty row. Return the new bank, the selected
    payload after the transition, and its presence flag.
    """
    incoming = torch.cat((payload, torch.ones(1)))
    sources = torch.stack((bank, incoming.expand_as(bank), empty.expand_as(bank)), dim=1)
    replacement = (instruction[None, :, None] * sources).sum(dim=1)
    updated = (1 - slot[:, None]) * bank + slot[:, None] * replacement
    selected = slot @ updated
    return updated, selected[:-1], bool(selected[-1])
