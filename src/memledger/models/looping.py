"""Damped interpolation between looped refinement passes.

Following the GLM-5 diagram, a pass combines its input state with the pass
output:

    x_next = x + beta * (h - x),  beta = sigmoid(Linear(RMSNorm(x))).

Beta is a per-token scalar in (0, 1).
"""

from __future__ import annotations

import torch
from torch import nn

from .norm import RMSNorm


class DampGate(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.norm = RMSNorm(d_model, eps)
        self.proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if x.shape != h.shape:
            raise ValueError("damp gate inputs must have the same shape")
        beta = torch.sigmoid(self.proj(self.norm(x)))
        return x + beta * (h - x)
