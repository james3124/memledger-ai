"""Host-side storage for the exact memory tier.

When the bounded device cache evicts tokens, they are written here instead of
being discarded. A block is a tuple of sequence-first tensors; the first tensor
is the searchable key (K for GQA, the latent for MLA). Blocks can be searched by
key similarity and fetched back for verification or fallback. v1 pages
single-sequence batches and stores unquantized tensors; capacity is unbounded
unless ``max_blocks`` is set.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch


@dataclass
class HostBlock:
    payload: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if not self.payload:
            raise ValueError("a block needs at least one tensor")
        lengths = {p.shape[0] for p in self.payload}
        if len(lengths) != 1:
            raise ValueError("all payload tensors must share the sequence length")

    @property
    def length(self) -> int:
        return self.payload[0].shape[0]

    @property
    def keys(self) -> torch.Tensor:
        return self.payload[0]

    @property
    def nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.payload)


class HostKVStore:
    def __init__(self, max_blocks: int = 0):
        if max_blocks < 0:
            raise ValueError("max_blocks must be non-negative")
        self.max_blocks = max_blocks
        self._blocks: OrderedDict[int, HostBlock] = OrderedDict()
        self._next_id = 0
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._blocks)

    def ids(self) -> tuple[int, ...]:
        return tuple(self._blocks)

    @property
    def nbytes(self) -> int:
        return sum(block.nbytes for block in self._blocks.values())

    @property
    def n_tokens(self) -> int:
        return sum(block.length for block in self._blocks.values())

    def put(self, payload: tuple[torch.Tensor, ...]) -> int:
        stored = tuple(p.detach().to("cpu") for p in payload)
        if stored[0].shape[0] == 0:
            raise ValueError("cannot store an empty block")
        block_id = self._next_id
        self._next_id += 1
        self._blocks[block_id] = HostBlock(stored)
        while self.max_blocks and len(self._blocks) > self.max_blocks:
            self._blocks.popitem(last=False)
        return block_id

    def get(self, block_id: int) -> HostBlock:
        if block_id not in self._blocks:
            self.misses += 1
            raise KeyError(block_id)
        self.hits += 1
        self._blocks.move_to_end(block_id)
        return self._blocks[block_id]

    def search(self, query: torch.Tensor, top_k: int = 1) -> list[int]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        q = query.reshape(-1).float()
        scored = []
        for block_id, block in self._blocks.items():
            keys = block.keys.reshape(block.length, -1).float()
            if keys.shape[1] != q.numel():
                raise ValueError("query dimension does not match stored keys")
            scored.append((float((keys @ q).max()), block_id))
        scored.sort(reverse=True)
        return [block_id for _, block_id in scored[:top_k]]

    def fetch(
        self, block_ids: list[int] | tuple[int, ...], dim: int = 0
    ) -> tuple[torch.Tensor, ...]:
        blocks = [self.get(block_id) for block_id in block_ids]
        if not blocks:
            return ()
        return tuple(
            torch.cat([block.payload[i] for block in blocks], dim=dim)
            for i in range(len(blocks[0].payload))
        )
