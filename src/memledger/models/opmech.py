"""Consolidation-Expansion Operator Mechanics (OpMech).

From arXiv:2605.09968. The central object (Definition 2.5) is the order-gap

    Ω(θ; e) = d( Q(P_e(θ)), P_e(Q(θ)) )

and its decision-facing variant

    Ω^π(θ; e) = d_Z( π(Q(P_e(θ))), π(P_e(Q(θ))) ).

`OrderGapStopper` implements the windowed stopping rule (eq. 24);
`ConsolidationScheduler` implements the accumulated-gap scheduling rule
(eq. 25). The KV adapters instantiate θ as one layer's KV cache, P_e as append,
Q as budget pruning, and π as an attention readout for a probe query.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Generic, TypeVar

import torch

from .attention import LayerKVCache, eviction_indices
from .quantization import cat_cache, dequantize, gather_cache

X = TypeVar("X")
Z = TypeVar("Z")


def order_gap(
    state: X,
    evidence,
    expand: Callable[[X, object], X],
    consolidate: Callable[[X], X],
    metric: Callable[[X, X], float],
) -> tuple[float, X, X]:
    """Ω(θ; e) plus both orderings, for inspection."""
    expanded_first = consolidate(expand(state, evidence))
    consolidated_first = expand(consolidate(state), evidence)
    return metric(expanded_first, consolidated_first), expanded_first, consolidated_first


def decision_order_gap(
    state: X,
    evidence,
    expand: Callable[[X, object], X],
    consolidate: Callable[[X], X],
    decision: Callable[[X], Z],
    metric: Callable[[Z, Z], float],
) -> float:
    """Ω^π(θ; e): the order-gap measured at the decision level."""
    a = decision(consolidate(expand(state, evidence)))
    b = decision(expand(consolidate(state), evidence))
    return metric(a, b)


@dataclass
class OrderGapStopper:
    """Windowed stopping rule: settle when the mean gap stays below epsilon."""

    epsilon: float
    window: int = 8
    min_steps: int = 1
    history: deque[float] = field(default_factory=deque)

    def __post_init__(self) -> None:
        if self.epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if self.window < 1:
            raise ValueError("window must be at least 1")
        self.history = deque(maxlen=self.window)

    def update(self, gap: float) -> bool:
        self.history.append(float(gap))
        if len(self.history) < max(self.min_steps, self.window):
            return False
        return sum(self.history) / len(self.history) < self.epsilon

    def reset(self) -> None:
        self.history.clear()


@dataclass
class ConsolidationScheduler:
    """Consolidate when the accumulated order-gap exceeds a cost threshold."""

    cost: float
    accumulated: float = 0.0

    def __post_init__(self) -> None:
        if self.cost <= 0:
            raise ValueError("cost must be positive")

    def update(self, gap: float) -> bool:
        self.accumulated += float(gap)
        if self.accumulated >= self.cost:
            self.accumulated = 0.0
            return True
        return False


# ---------------------------------------------------------------------------
# KV-cache instantiation


def kv_expand(
    cache: LayerKVCache | None,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    new_score: torch.Tensor,
) -> LayerKVCache:
    if cache is None:
        return LayerKVCache(k=new_k, v=new_v, score=new_score)
    return LayerKVCache(
        k=cat_cache(cache.k, new_k, dim=2),
        v=cat_cache(cache.v, new_v, dim=2),
        score=torch.cat((cache.score, new_score), dim=1),
        budget=cache.budget,
        window=cache.window,
    )


def kv_prune(
    cache: LayerKVCache,
    budget: int | None = None,
    window: int | None = None,
) -> LayerKVCache:
    budget = cache.budget if budget is None else budget
    window = cache.window if window is None else window
    keep = eviction_indices(cache.score, budget, window)
    if keep is None:
        return cache
    return LayerKVCache(
        k=gather_cache(cache.k, 2, keep),
        v=gather_cache(cache.v, 2, keep),
        score=cache.score.gather(1, keep),
        budget=budget,
        window=window,
    )


def attention_readout(cache: LayerKVCache, query: torch.Tensor) -> torch.Tensor:
    """π(cache): one attention step for a probe query, shape (B, H, Dv)."""
    if query.dim() == 3:
        query = query[:, :, None, :]
    k = dequantize(cache.k, query.dtype)
    v = dequantize(cache.v, query.dtype)
    if query.shape[1] % k.shape[1] != 0:
        raise ValueError("query heads must be a multiple of KV heads")
    repeat = query.shape[1] // k.shape[1]
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = (query @ k.transpose(-1, -2)) / math.sqrt(query.shape[-1])
    return (scores.softmax(dim=-1) @ v).squeeze(2)


def kv_order_gap(
    cache: LayerKVCache,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    new_score: torch.Tensor,
    query: torch.Tensor,
    budget: int | None = None,
    window: int | None = None,
) -> tuple[float, LayerKVCache, LayerKVCache]:
    """Decision-level order-gap for prune-vs-append on one KV cache."""
    budget = cache.budget if budget is None else budget
    window = cache.window if window is None else window

    def expand(state: LayerKVCache, evidence) -> LayerKVCache:
        return kv_expand(state, *evidence)

    def consolidate(state: LayerKVCache) -> LayerKVCache:
        return kv_prune(state, budget, window)

    def metric(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(a - b))

    gap = decision_order_gap(
        cache,
        (new_k, new_v, new_score),
        expand,
        consolidate,
        decision=lambda state: attention_readout(state, query),
        metric=metric,
    )
    expanded_first = consolidate(expand(cache, (new_k, new_v, new_score)))
    consolidated_first = expand(consolidate(cache), (new_k, new_v, new_score))
    return gap, expanded_first, consolidated_first
