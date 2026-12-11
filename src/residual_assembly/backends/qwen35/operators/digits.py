"""Frozen IS_DIGIT operation on Qwen3.5-4B-Base native token embeddings."""
from importlib.resources import files

import torch
from safetensors.torch import load_file


class DigitReadout(torch.nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        filename = files("residual_assembly") / "assets" / "digits.safetensors" if weights is None else weights
        state = load_file(str(filename))
        self.register_buffer('weights', state['weights'])
        self.register_buffer('bias', state['bias'])

    def logits(self, hidden):
        x = hidden.float()
        rms_inverse = x.square().mean(-1, keepdim=True).clamp_min(1e-12).rsqrt()
        return (x * rms_inverse) @ self.weights + self.bias

    def forward(self, hidden):
        return self.logits(hidden) > 0
