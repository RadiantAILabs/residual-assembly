"""The request-local BF16 operands of the released joint receiver."""

from dataclasses import dataclass
from hashlib import sha256

import torch


@dataclass(frozen=True)
class DonorOrigin:
    role: str
    value: str
    kind: str
    index: int | None
    request_sha256: str
    native_job: str
    receipt_sha256: str
    state_sha256: str
    first_token_id: int


@dataclass(frozen=True, eq=False)
class FieldDonor:
    origin: DonorOrigin
    state: torch.Tensor


def valid_donors(proposed, issued):
    """A replacement can rebuild storage while keeping each issued role and native state."""
    if type(proposed) is not tuple or len(proposed) != len(issued):
        return False
    for row, original in zip(proposed, issued, strict=True):
        if type(row) is not FieldDonor or row.origin is not original.origin:
            return False
        state = row.state
        if (type(state) is not torch.Tensor or state.device.type != "cpu" or state.layout != torch.strided
                or state.shape != (2560,) or state.dtype != torch.bfloat16 or state.is_neg() or not state.is_contiguous()):
            return False
        if sha256(state.detach().view(torch.uint8).numpy().tobytes()).hexdigest() != original.origin.state_sha256:
            return False
    return True
