"""Estimate an anchor and its predecessor from first-decision Qwen attention and digit bits."""
import json
from importlib.resources import files
from pathlib import Path

import torch
from torch import nn


class SourceSelector(nn.Module):
    """Apply fitted readouts to [batch, head, position] attention rows."""

    def __init__(self, filename=None):
        super().__init__()
        path = Path(filename or (files("residual_assembly") / "assets" / "source-selector.json"))
        bank = json.loads(path.read_text())
        self.cutoff = bank["relativeCutoff"]
        for name in ("rawPredecessor", "anchorIdentity", "wordEligibility"):
            self.register_buffer(name, torch.tensor(bank[name], dtype=torch.float64))
        for name in ("ordinal", "anchor", "predecessor"):
            for key, values in bank[name].items():
                self.register_buffer(f"{name}_{key}", torch.tensor(values, dtype=torch.float64))

    @staticmethod
    def unique_peak(scores):
        """Return one index per batch row, with -1 for a tie or nonfinite maximum."""
        best, index = scores.max(-1)
        valid = best.isfinite() & (scores == best[:, None]).sum(-1).eq(1)
        return index.masked_fill(~valid, -1)

    def score(self, features, name):
        centered = (features - getattr(self, name + "_mean")) / getattr(self, name + "_sd")
        return centered @ getattr(self, name + "_weights")

    def forward(self, attention, digit_bits):
        """Return the anchor index, predecessor index, and estimated ordinal per input."""
        batch, heads, length = attention.shape
        if heads != 112 or length < 2 or digit_bits.shape != (batch, length) or digit_bits.dtype != torch.bool:
            raise ValueError("Expected 112 attention rows and one Boolean per unpadded input position")
        attention = attention.double()
        log_attention = attention.clamp_min(1e-8).log()
        position = torch.arange(length, dtype=attention.dtype, device=attention.device) / (length - 1)
        row_mass = attention.sum(-1)
        if not (attention.isfinite().all() and (attention >= 0).all() and (row_mass > 0).all()):
            raise ValueError("Expected finite nonnegative attention with positive row sums")

        # The ordinal readout uses each head's mean source position and normalized entropy.
        entropy = (
            row_mass.log() - torch.special.xlogy(attention, attention).sum(-1) / row_mass
        ) / attention.new_tensor(length).log()
        moments = torch.stack(((attention @ position) / row_mass, entropy), dim=-1).flatten(1)
        ordinal = (moments - self.ordinal_mean) @ self.ordinal_weights
        standardized = (
            log_attention - log_attention.mean(-1, keepdim=True)
        ) / log_attention.var(-1, correction=0, keepdim=True).clamp_min(0.01).sqrt()
        token_features = standardized.transpose(1, 2)
        identity = token_features @ self.anchorIdentity[:-1] + self.anchorIdentity[-1]
        word = token_features @ self.wordEligibility[:-1] + self.wordEligibility[-1]
        raw = log_attention.transpose(1, 2) @ self.rawPredecessor

        # Mass strictly to either side helps distinguish repeated occurrences of one anchor.
        mass = (3 * (identity - identity.amax(-1, keepdim=True) - self.cutoff)).sigmoid()
        left = mass.cumsum(-1) - mass
        right = mass.sum(-1, keepdim=True) - left - mass
        pos = position.expand_as(identity)
        basis = torch.stack(
            (identity, pos, pos.square(), identity * pos, left, right,
             left.square(), right.square(), left * right),
            dim=-1,
        )
        anchor = self.score(torch.cat((basis, basis * ordinal[:, None, None]), dim=-1), "anchor")
        anchor_probs = anchor.softmax(-1)

        # For each candidate position, look up anchor probabilities at offsets -8 through +8.
        # Prefix sums give the estimated word mass strictly between the candidate and neighbor.
        word_probs = word.sigmoid()
        prefix = torch.nn.functional.pad(word_probs.cumsum(-1), (1, 0))
        candidate = torch.arange(length, device=attention.device)[:, None]
        neighbor = candidate + torch.arange(-8, 9, device=attention.device)[None, :]
        valid = (neighbor >= 0) & (neighbor < length)
        neighbor = neighbor.clamp(0, length - 1)
        neighbors = anchor_probs[:, neighbor].masked_fill(~valid, 0)
        between = prefix[:, torch.maximum(candidate, neighbor)] - prefix[:, torch.minimum(candidate, neighbor) + 1]
        between = between.masked_fill((candidate == neighbor) | ~valid, 0)
        local = torch.cat((raw[:, :, None], neighbors, word[:, :, None], neighbors * between), dim=-1)
        predecessor = self.score(local, "predecessor").masked_fill(digit_bits, -torch.inf)
        return self.unique_peak(anchor), self.unique_peak(predecessor), ordinal


def signed_read(mixture, values, source, gain):
    """Write at one head. A tied/empty selection preserves that lane's native read."""
    native = mixture.float()
    safe = source.clamp_min(0)
    selected = values[torch.arange(len(source), device=source.device), safe].float()
    if gain == 1:
        changed = selected
    else:
        changed = native + gain * (selected - native)
    return torch.where(source[:, None] >= 0, changed.to(mixture.dtype), mixture)


def joint_read(mixture, values, source, gains, groups):
    """Apply one shared calibrated gain per query head at its internally selected source."""
    lane = torch.arange(len(source), device=source.device)
    selected = values[lane, :, source.clamp_min(0), :].repeat_interleave(groups, dim=1)
    native = mixture.float()
    changed = native + gains[None, :, None] * (selected.float() - native)
    return torch.where(source[:, None, None] >= 0, changed.to(mixture.dtype), mixture)
