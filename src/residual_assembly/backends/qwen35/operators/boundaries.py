"""Predict starts and continuation pieces from raw Qwen embeddings."""
import torch
from safetensors.torch import load_file

from .digits import DigitReadout


def features(hidden):
    """RMS-normalize each input embedding along its feature axis."""
    x = hidden.float()
    return x * x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()


def boundaries(classes, digit_bits):
    """Tag a leading continuation as a start, and exclude all digit positions."""
    tags = classes.clone()
    tags[..., 0] = torch.where(tags[..., 0] == 2, 1, tags[..., 0])
    return tags.masked_fill(digit_bits, 0)


class WordBoundary(torch.nn.Module):
    def __init__(self, fitted):
        super().__init__()
        self.lexical = torch.nn.Linear(2560, 3)
        self.lexical.load_state_dict(load_file(str(fitted)))
        self.digits = DigitReadout()

    def forward(self, hidden):
        return boundaries(self.lexical(features(hidden)).argmax(-1), self.digits(hidden))


def cached_boundaries(starts, digits):
    """Combine spacing and digit bits into outside (0), start (1), or continuation (2)."""
    skip = digits.clone()
    skip[..., :-1] |= digits[..., 1:]
    first = starts.clone()
    first[..., 0] = True
    first[..., 1:] |= digits[..., :-1]
    return torch.where(first, 1, 2).masked_fill(skip, 0)


class QuadraticSpace(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2560, 1)
        self.left = torch.nn.Linear(2560, 16, bias=False)
        self.right = torch.nn.Linear(2560, 16, bias=False)

    def forward(self, x):
        return self.linear(x) + (self.left(x) * self.right(x)).mean(-1, keepdim=True)


class CachedWordBoundary(torch.nn.Module):
    def __init__(self, fitted, quadratic=False):
        super().__init__()
        self.space = QuadraticSpace() if quadratic else torch.nn.Linear(2560, 1)
        self.space.load_state_dict(load_file(str(fitted)))
        self.digits = DigitReadout()

    def forward(self, hidden):
        starts = self.space(features(hidden)).squeeze(-1) > 0
        return cached_boundaries(starts, self.digits(hidden))
