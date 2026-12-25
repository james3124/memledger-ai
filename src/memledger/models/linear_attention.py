"""Gated linear attention with a fixed-size recurrent state.

The state is (per head) Dk x Dv, so inference memory is constant in context
length. The chunked form below is exact: intra-chunk causal attention with a
decay bias, plus an inter-chunk state carry. A naive step-by-step reference is
used in the tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


@dataclass
class GLAState:
    s: torch.Tensor  # (B, H, Dk, Dv)


def chunked_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    state: GLAState | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, GLAState]:
    """q, k: (B,H,T,Dk); v: (B,H,T,Dv); log_decay: (B,H,T) <= 0."""
    bsz, n_heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if seq_len == 1:
        prev = state.s if state is not None else q.new_zeros(bsz, n_heads, dk, dv)
        decay = log_decay[..., 0].exp()
        s = decay[..., None, None] * prev + k[..., 0, :, None] * v[..., 0, None, :]
        out = torch.einsum("bhd,bhde->bhe", q[..., 0, :], s)
        return out.unsqueeze(2), GLAState(s)

    pad = (-seq_len) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, pad), value=0.0)

    n_chunks = (seq_len + pad) // chunk_size
    q = q.view(bsz, n_heads, n_chunks, chunk_size, dk)
    k = k.view(bsz, n_heads, n_chunks, chunk_size, dk)
    v = v.view(bsz, n_heads, n_chunks, chunk_size, dv)
    log_decay = log_decay.view(bsz, n_heads, n_chunks, chunk_size)

    # cumulative log decay within each chunk, l_t = sum_{s<=t} log a_s
    l = log_decay.cumsum(dim=-1)

    s = state.s if state is not None else q.new_zeros(bsz, n_heads, dk, dv)
    causal = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device))
    outputs = []

    for n in range(n_chunks):
        qn = q[:, :, n]
        kn = k[:, :, n]
        vn = v[:, :, n]
        ln = l[:, :, n]  # (B,H,C)

        # intra-chunk: (q_t . k_s) * exp(l_t - l_s) for s <= t
        diff = (ln[..., :, None] - ln[..., None, :]).clamp(max=0.0)
        decay = torch.exp(diff) * causal
        attn = torch.einsum("bhtd,bhsd->bhts", qn, kn) * decay

        # inter-chunk: q_t * exp(l_t) @ state
        q_dec = qn * ln.exp()[..., None]
        out = attn @ vn + q_dec @ s

        # state update: S <- exp(l_end) S + sum_s exp(l_end - l_s) k_s v_s^T
        l_end = ln[..., -1:]
        k_dec = kn * torch.exp(l_end - ln)[..., None]
        s = torch.exp(l_end)[..., None] * s + torch.einsum("bhtd,bhte->bhde", k_dec, vn)
        outputs.append(out)

    out = torch.cat(outputs, dim=2)[:, :, :seq_len]
    return out, GLAState(s)


class GatedLinearAttention(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        sensitivity: float = 0.5,
        timescales: Sequence[float] | None = None,
    ):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.chunk_size = cfg.gla_chunk_size
        self.dami_sensitivity = float(sensitivity)
        self.dami_timescales = tuple(
            cfg.gla_head_timescales() if timescales is None else timescales
        )
        if len(self.dami_timescales) != self.n_heads:
            raise ValueError("timescales must provide one value per head")
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self._dami_applied = False
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        if cfg.gla_init_mode == "dami":
            self.apply_dami_initialization(
                self.dami_sensitivity, self.dami_timescales
            )
        else:
            nn.init.constant_(self.gate_proj.bias, cfg.gla_gate_init)

    def apply_dami_initialization(
        self, sensitivity: float, timescales: Sequence[float]
    ) -> None:
        """Scale gate weights by sensitivity and set analytic timescale biases."""
        if not 0.0 < sensitivity <= 1.0:
            raise ValueError("sensitivity must be in (0, 1]")
        if len(timescales) != self.n_heads:
            raise ValueError("timescales must provide one value per head")
        if any(tau < 1 for tau in timescales):
            raise ValueError("timescales must be at least 1 token")

        biases = []
        for tau in timescales:
            decay = math.exp(-1.0 / float(tau))
            decay = min(max(decay, 1e-6), 1.0 - 1e-6)
            biases.append(math.log(decay / (1.0 - decay)))
        scale = (
            float(sensitivity) / self.dami_sensitivity
            if getattr(self, "_dami_applied", False)
            else float(sensitivity)
        )
        with torch.no_grad():
            self.gate_proj.weight.mul_(scale)
            self.gate_proj.bias.copy_(
                torch.tensor(biases, dtype=self.gate_proj.bias.dtype)
            )
        self.dami_sensitivity = float(sensitivity)
        self.dami_timescales = tuple(float(tau) for tau in timescales)
        self._dami_applied = True

    def forward(
        self,
        x: torch.Tensor,
        past: GLAState | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, GLAState | None]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        log_decay = F.logsigmoid(self.gate_proj(x)).transpose(1, 2)

        out, state = chunked_gla(
            q, k, v, log_decay, state=past, chunk_size=self.chunk_size
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out), (state if use_cache else None)
