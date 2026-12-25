"""Hierarchical summary sketch and dense retrieval (the conceptual memory tier).

The exact ledger stores verbatim spans and answers identifier queries by
lookup. The sketch is the complementary *lossy* tier for conceptual/paraphrase
queries where no verifiable identifier is present. It builds a tree of segment
summaries over the ledger and retrieves the best-matching summaries by vector
similarity.

There is no pretrained embedder in this dependency-free prototype: the default
embedder is a deterministic hashed bag-of-tokens baseline. Any callable
``embedder(text) -> Sequence[float]`` can be supplied, so a learned dense
encoder can be dropped in without changing the sketch or router APIs.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence

from .ledger import TokenLedger

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
DEFAULT_LEVEL_SIZES = (64, 512, 4096)


def hashing_embedding(text: str, dim: int = 64) -> tuple[float, ...]:
    """Deterministic signed feature-hashing embedding, L2-normalized."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    vector = [0.0] * dim
    tokens = _WORD_RE.findall(text.casefold())
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        index = raw % dim
        sign = 1.0 if (raw >> 63) & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm > 0.0:
        vector = [value / norm for value in vector]
    return tuple(vector)


def _normalize_vector(vector: Sequence[float], dim: int | None = None) -> tuple[float, ...]:
    values = tuple(float(v) for v in vector)
    if not values:
        raise ValueError("embedding must not be empty")
    if dim is not None and len(values) != dim:
        raise ValueError(f"embedding must have dimension {dim}")
    norm = math.sqrt(sum(v * v for v in values))
    if norm > 0.0:
        values = tuple(v / norm for v in values)
    return values


@dataclass(frozen=True)
class SummaryNode:
    node_id: int
    level: int
    span_ids: tuple[int, ...]
    text: str
    vector: tuple[float, ...]
    n_tokens: int
    children: tuple[int, ...] = ()


@dataclass(frozen=True)
class SketchHit:
    node: SummaryNode
    score: float


class SummarySketch:
    """Hierarchical summaries with a dense index over every tree node.

    Args:
        level_sizes: target token capacities for the summary levels. Leaf
            summaries cover one ledger span; higher levels merge children until
            the segment token budget is reached. ``level_sizes`` may be empty to
            keep only leaf summaries.
        embedder: callable text -> vector. Defaults to :func:`hashing_embedding`.
        dim: embedding dimension used/validated for all nodes.
    """

    def __init__(
        self,
        *,
        level_sizes: Sequence[int] = DEFAULT_LEVEL_SIZES,
        embedder: Callable[[str], Sequence[float]] | None = None,
        dim: int = 64,
    ):
        if any(size <= 0 for size in level_sizes):
            raise ValueError("level sizes must be positive")
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.level_sizes = tuple(int(size) for size in level_sizes)
        self.dim = int(dim)
        self._embedder = embedder or (lambda text: hashing_embedding(text, self.dim))
        self.nodes: tuple[SummaryNode, ...] = ()
        self._by_span: dict[int, tuple[int, ...]] = {}

    def _embed(self, text: str) -> tuple[float, ...]:
        return _normalize_vector(self._embedder(text), self.dim)

    def build(self, ledger: TokenLedger) -> "SummarySketch":
        """Build the summary tree over all spans currently in ``ledger``."""
        spans = ledger.spans()
        nodes: list[SummaryNode] = []
        by_span: dict[int, list[int]] = {span.span_id: [] for span in spans}

        for span in spans:
            node = SummaryNode(
                node_id=len(nodes),
                level=0,
                span_ids=(span.span_id,),
                text=span.text,
                vector=self._embed(span.text),
                n_tokens=len(span.tokens),
            )
            nodes.append(node)
            by_span[span.span_id].append(node.node_id)

        current = [node.node_id for node in nodes]
        for level, capacity in enumerate(self.level_sizes, start=1):
            if not current:
                break
            groups: list[list[int]] = []
            group: list[int] = []
            group_tokens = 0
            for node_id in current:
                node_tokens = nodes[node_id].n_tokens
                if group and group_tokens + node_tokens > capacity:
                    groups.append(group)
                    group, group_tokens = [], 0
                group.append(node_id)
                group_tokens += node_tokens
            if group:
                groups.append(group)

            next_level: list[int] = []
            for children in groups:
                child_nodes = [nodes[child_id] for child_id in children]
                span_ids = tuple(
                    dict.fromkeys(
                        span_id for child in child_nodes for span_id in child.span_ids
                    )
                )
                parent = SummaryNode(
                    node_id=len(nodes),
                    level=level,
                    span_ids=span_ids,
                    text="\n".join(child.text for child in child_nodes),
                    vector=self._embed(" ".join(child.text for child in child_nodes)),
                    n_tokens=sum(child.n_tokens for child in child_nodes),
                    children=tuple(children),
                )
                nodes.append(parent)
                next_level.append(parent.node_id)
                for span_id in span_ids:
                    by_span[span_id].append(parent.node_id)
            if len(next_level) <= 1:
                break
            current = next_level

        self.nodes = tuple(nodes)
        self._by_span = {k: tuple(v) for k, v in by_span.items()}
        return self

    @classmethod
    def from_ledger(
        cls,
        ledger: TokenLedger,
        *,
        level_sizes: Sequence[int] = DEFAULT_LEVEL_SIZES,
        embedder: Callable[[str], Sequence[float]] | None = None,
        dim: int = 64,
    ) -> "SummarySketch":
        sketch = cls(level_sizes=level_sizes, embedder=embedder, dim=dim)
        return sketch.build(ledger)

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def nbytes(self) -> int:
        """Sketch storage: text/UTF-8 bytes plus float32 summary vectors."""
        return sum(
            len(node.text.encode("utf-8")) + len(node.vector) * 4
            for node in self.nodes
        )

    def nodes_for_span(self, span_id: int) -> tuple[SummaryNode, ...]:
        return tuple(self.nodes[node_id] for node_id in self._by_span.get(span_id, ()))

    def search(self, query: str, top_k: int = 1) -> list[SketchHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not self.nodes:
            return []
        q = self._embed(query)
        hits = [
            SketchHit(node, sum(a * b for a, b in zip(q, node.vector)))
            for node in self.nodes
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def retrieve_spans(self, query: str, top_k: int = 1) -> tuple[int, ...]:
        """Return the best matching span id(s) for a query."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        hits = self.search(query, top_k=len(self.nodes) or 1)
        result: list[int] = []
        for hit in hits:
            for span_id in hit.node.span_ids:
                if span_id not in result:
                    result.append(span_id)
                if len(result) >= top_k:
                    return tuple(result)
        return tuple(result)

    def memory_state(
        self,
        embedding,
        query: str,
        *,
        top_k: int = 1,
        max_slots: int | None = None,
    ):
        """Turn retrieved summaries into ``MemoryState`` slots.

        The sketch prefix is recomputed each forward and never written to the
        text KV cache. Imported lazily so the sketch works without torch.
        """
        if max_slots is not None and max_slots < 1:
            raise ValueError("max_slots must be positive")
        import torch

        from .models.memory import MemoryState, sinusoidal_positions

        hits = self.search(query, top_k=top_k)
        dim = getattr(embedding, "embedding_dim", None)
        device = embedding.weight.device if hasattr(embedding, "weight") else "cpu"
        dtype = embedding.weight.dtype if hasattr(embedding, "weight") else torch.float32
        if dim is None:
            dim = self.dim
        if not hits:
            return MemoryState(
                tokens=torch.zeros(1, 0, dim, device=device, dtype=dtype),
                mask=torch.zeros(1, 0, dtype=torch.bool, device=device),
                sources=(),
            )

        # Deterministically fold/project each summary vector to model width.
        slots = torch.zeros(len(hits), dim, device=device, dtype=dtype)
        for i, hit in enumerate(hits):
            for j, value in enumerate(hit.node.vector):
                slots[i, j % dim] += value
        tokens = slots[None] + sinusoidal_positions(
            len(hits), dim, device=device, dtype=dtype
        )[None]
        sources = tuple(f"sketch:{hit.node.node_id}" for hit in hits)
        if max_slots is not None and len(hits) > max_slots:
            tokens = tokens[:, -max_slots:]
            sources = sources[-max_slots:]
        mask = torch.ones(1, tokens.shape[1], dtype=torch.bool, device=device)
        return MemoryState(tokens=tokens, mask=mask, sources=sources)
