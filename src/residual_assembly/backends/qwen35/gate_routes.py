"""Select partial gate rows without writing into checkpoint tensors."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Part:
    layer: int
    column: int
    rows: tuple

    def route(self, op, params):
        order = list(self.rows)
        if op == "permute":
            sources, = params
            destinations = range(len(sources))
        else:
            destinations = params if op == "swap" else params[0]
            sources = destinations[1:] + destinations[:1]
        if max(sources) >= len(order):
            raise ValueError("Permutation exceeds gate width")
        for dst, src in zip(destinations, sources):
            order[dst] = self.rows[src]
        return Part(self.layer, self.column, tuple(order))


@dataclass(frozen=True)
class Gate:
    left: Part
    right: Part
    matrix: torch.Tensor | None = None

    @property
    def layer(self):
        return self.left.layer

    def materialize(self, weight):
        if self.matrix is not None:
            return self
        k = self.left.column
        matrix = torch.cat([weight[list(self.left.rows), :k], weight[list(self.right.rows), k:]], dim=1)
        return Gate(self.left, self.right, matrix)

    def project(self, x, weight):
        if self.matrix is not None:
            return F.linear(x, self.matrix)
        k = self.left.column
        # Match the experiment's separate FP32 partial products before SiLU.
        a = F.linear(x[..., :k].float(), weight[:, :k].float())
        b = F.linear(x[..., k:].float(), weight[:, k:].float())
        return (a[..., list(self.left.rows)] + b[..., list(self.right.rows)]).to(x.dtype)

    def hook(self, module, args, output):
        if module.bias is not None:
            raise ValueError("Expected a bias-free gate projection")
        changed = output.clone()
        changed[:, -1] = self.project(args[0][:, -1], module.weight)
        return changed
