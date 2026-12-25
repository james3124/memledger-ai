"""External memory read path.

Memory is a short sequence of learned embeddings produced by the ledger, the
summary sketch, or the event state. It is consumed as extra K/V in the normal
self-attention (a prefix), so it adds no parameters and the text KV cache never
stores it: memory is recomputed from the current memory state at each step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from ..ledger import TokenLedger


@dataclass
class MemoryState:
    """Memory tokens for one batch.

    ``mask`` is True for real memory slots and False for padding. ``sources``
    labels each slot with its provenance ("ledger", "sketch", "state") for
    citation and ablations.
    """

    tokens: torch.Tensor
    mask: torch.Tensor | None = None
    sources: tuple[str, ...] | None = field(default=None)

    def __post_init__(self) -> None:
        if self.tokens.dim() != 3:
            raise ValueError("memory tokens must be (batch, slots, d_model)")
        if self.mask is not None:
            if self.mask.shape != self.tokens.shape[:2]:
                raise ValueError("memory mask must be (batch, slots)")
        if self.sources is not None and len(self.sources) != self.tokens.shape[1]:
            raise ValueError("sources must label every memory slot")


def sinusoidal_positions(
    length: int, dim: int, device=None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Deterministic position signal, so memory slots are not a bag of tokens."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if dim % 2 != 0:
        raise ValueError("dim must be even")
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe.to(dtype)


def ledger_memory_state(
    embedding: torch.nn.Embedding,
    ledger: TokenLedger,
    identifier: str,
    max_slots: int | None = None,
    normalize: bool = True,
) -> MemoryState:
    """Turn exact ledger spans into memory slots for the model.

    Keeps the most recent ``max_slots`` tokens when the span is too long. The
    returned slots are token embeddings plus a sinusoidal position signal; the
    KV for them is recomputed at each forward and never stored.
    """
    if max_slots is not None and max_slots < 1:
        raise ValueError("max_slots must be positive")

    spans = ledger.lookup(identifier, normalize=normalize)
    token_ids = [token for span in spans for token in span.tokens]
    sources = [f"ledger:{span.span_id}" for span in spans for _ in span.tokens]
    if max_slots is not None:
        token_ids = token_ids[-max_slots:]
        sources = sources[-max_slots:]

    device = embedding.weight.device
    dtype = embedding.weight.dtype
    if not token_ids:
        return MemoryState(
            tokens=torch.zeros(1, 0, embedding.embedding_dim, device=device, dtype=dtype),
            mask=torch.zeros(1, 0, dtype=torch.bool, device=device),
            sources=(),
        )

    ids = torch.tensor([token_ids], device=device)
    tokens = embedding(ids) + sinusoidal_positions(
        len(token_ids), embedding.embedding_dim, device=device, dtype=dtype
    )[None]
    return MemoryState(
        tokens=tokens,
        mask=torch.ones(1, len(token_ids), dtype=torch.bool, device=device),
        sources=tuple(sources),
    )
