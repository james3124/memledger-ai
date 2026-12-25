"""Causal self-attention variants.

- ``CausalSelfAttention``: GQA with RoPE and a bounded KV cache.
- ``LatentAttention``: MLA-style cache that stores a low-rank KV latent plus
  absolute positions, reconstructing K/V at read time.

Both read external memory as a K/V prefix and share the same mask, score, and
eviction helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .memory import MemoryState
from .paging import HostKVStore
from .sparse_attention import (
    IndexState,
    block_sparse_attention,
    select_blocks,
    select_blocks_hierarchical,
)
from .quantization import (
    QuantizedTensor,
    cache_detach,
    cache_nbytes,
    cat_cache,
    dequantize,
    gather_cache,
    maybe_quantize,
)


# ---------------------------------------------------------------------------
# RoPE


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: (B, H, T, D); cos, sin: (T, D)
    return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_single(q, cos, sin), apply_rope_single(k, cos, sin)


def rope_frequencies(head_dim: int, theta: float) -> torch.Tensor:
    """Inverse frequencies, so positions can be rotated on the fly.

    Materializing a (max_seq_len, head_dim) cos/sin table costs gigabytes at
    million-token contexts; computing the rotation for the active positions
    costs nothing persistent.
    """
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))


def rope_embeddings(
    positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin for arbitrary positions. positions: (...); inv_freq: (D/2,)."""
    freqs = positions.float()[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


# ---------------------------------------------------------------------------
# Masks and eviction


def causal_validity_mask(
    bsz: int,
    seq_len: int,
    text_len: int,
    mem_len: int,
    past_len: int | None,
    attention_mask: torch.Tensor | None,
    memory_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Boolean SDPA mask (True = keep), or None for the fast path.

    ``past_len`` is the length of the unpruned past, or None during prefill.
    """
    if (
        attention_mask is None
        and mem_len == 0
        and not (past_len is not None and seq_len > 1)
    ):
        return None

    if attention_mask is not None:
        text_valid = attention_mask.bool()
    else:
        text_valid = torch.ones(bsz, text_len, dtype=torch.bool, device=device)

    if past_len is None:
        causal = torch.arange(text_len, device=device)[None, :] <= torch.arange(
            seq_len, device=device
        )[:, None]
    elif seq_len == 1:
        causal = torch.ones(seq_len, text_len, dtype=torch.bool, device=device)
    else:
        qpos = past_len + torch.arange(seq_len, device=device)
        causal = torch.arange(text_len, device=device)[None, :] <= qpos[:, None]
    text_mask = text_valid[:, None, :] & causal[None, :, :]

    if mem_len:
        if memory_mask is not None:
            mem_valid = memory_mask.bool()
        else:
            mem_valid = torch.ones(bsz, mem_len, dtype=torch.bool, device=device)
        mem_mask = mem_valid[:, None, None, :].expand(bsz, 1, seq_len, mem_len)
        return torch.cat((mem_mask, text_mask[:, None]), dim=-1)
    return text_mask[:, None]


def accumulated_score(
    q_last: torch.Tensor,
    k_text: torch.Tensor,
    score: torch.Tensor,
    n_kv_heads: int,
) -> torch.Tensor:
    """Accumulate a detached max-over-heads query-key proxy for each key."""
    bsz, n_heads, _ = q_last.shape
    repeat = n_heads // n_kv_heads
    if repeat > 1:
        q_grouped = q_last.reshape(bsz, n_kv_heads, repeat, -1).amax(dim=2)
    else:
        q_grouped = q_last
    step = torch.einsum("bhd,bhsd->bhs", q_grouped, k_text).amax(dim=1)
    return (score + step).detach()


def eviction_indices(
    score: torch.Tensor, budget: int, window: int
) -> torch.Tensor | None:
    """Indices to keep, or None when the cache is within budget."""
    if budget <= 0 or score.shape[1] <= budget:
        return None

    bsz, seq_len = score.shape
    window = min(window, budget)
    keep_n = budget - window
    recent_start = seq_len - window

    if keep_n > 0:
        old = score.clone()
        old[:, recent_start:] = float("-inf")
        top = old.topk(keep_n, dim=1).indices
        recent = torch.arange(recent_start, seq_len, device=score.device).expand(bsz, -1)
        return torch.cat((top, recent), dim=1).sort(dim=1).values
    return torch.arange(recent_start, seq_len, device=score.device).expand(bsz, -1)


def grouped_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    repeat = n_heads // n_kv_heads
    if repeat > 1:
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if attn_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


# ---------------------------------------------------------------------------
# Caches


@dataclass
class LayerKVCache:
    """Materialized text K/V for one layer, plus eviction scores."""

    k: torch.Tensor
    v: torch.Tensor
    score: torch.Tensor
    budget: int = 0
    window: int = 0

    @property
    def length(self) -> int:
        return self.k.shape[2]

    @property
    def nbytes(self) -> int:
        return (
            cache_nbytes(self.k)
            + cache_nbytes(self.v)
            + self.score.numel() * self.score.element_size()
        )

    def select(self, index: torch.Tensor) -> "LayerKVCache":
        return LayerKVCache(
            k=self.k.index_select(2, index),
            v=self.v.index_select(2, index),
            score=self.score.index_select(1, index),
            budget=self.budget,
            window=self.window,
        )

    def truncate(self, length: int) -> "LayerKVCache":
        if self.budget > 0:
            raise ValueError("cannot truncate a pruned cache")
        if not 0 < length <= self.length:
            raise ValueError("length out of range")
        if not isinstance(self.k, torch.Tensor):
            raise ValueError("cannot truncate a quantized cache")
        return LayerKVCache(
            k=self.k[:, :, :length],
            v=self.v[:, :, :length],
            score=self.score[:, :length],
            budget=self.budget,
            window=self.window,
        )

    def clone(self) -> "LayerKVCache":
        def copy(x):
            if isinstance(x, torch.Tensor):
                return x.clone()
            return QuantizedTensor(x.data.clone(), x.scale.clone(), x.bits)

        return LayerKVCache(
            k=copy(self.k),
            v=copy(self.v),
            score=self.score.clone(),
            budget=self.budget,
            window=self.window,
        )


@dataclass
class LatentKVCache:
    """Low-rank KV latent and absolute positions for one MLA layer."""

    c: torch.Tensor  # (B, S, latent)
    pos: torch.Tensor  # (B, S)
    score: torch.Tensor  # (B, S)
    budget: int = 0
    window: int = 0

    @property
    def length(self) -> int:
        return self.c.shape[1]

    @property
    def nbytes(self) -> int:
        return (
            cache_nbytes(self.c)
            + self.pos.numel() * self.pos.element_size()
            + self.score.numel() * self.score.element_size()
        )

    def select(self, index: torch.Tensor) -> "LatentKVCache":
        return LatentKVCache(
            c=self.c.gather(1, index[..., None].expand(-1, -1, self.c.shape[-1])),
            pos=self.pos.gather(1, index),
            score=self.score.gather(1, index),
            budget=self.budget,
            window=self.window,
        )

    def truncate(self, length: int) -> "LatentKVCache":
        if self.budget > 0:
            raise ValueError("cannot truncate a pruned cache")
        if not 0 < length <= self.length:
            raise ValueError("length out of range")
        if not isinstance(self.c, torch.Tensor):
            raise ValueError("cannot truncate a quantized cache")
        return LatentKVCache(
            c=self.c[:, :length],
            pos=self.pos[:, :length],
            score=self.score[:, :length],
            budget=self.budget,
            window=self.window,
        )

    def clone(self) -> "LatentKVCache":
        c = self.c.clone() if isinstance(self.c, torch.Tensor) else QuantizedTensor(
            self.c.data.clone(), self.c.scale.clone(), self.c.bits
        )
        return LatentKVCache(
            c=c,
            pos=self.pos.clone(),
            score=self.score.clone(),
            budget=self.budget,
            window=self.window,
        )


@dataclass
class SharedLatent:
    """The shared KV latent + positions for one cross-layer sharing group."""

    c: torch.Tensor | QuantizedTensor
    pos: torch.Tensor


@dataclass
class KVShareState:
    """Per-forward handoff of anchor caches to non-anchor latent layers."""

    latents: dict[int, SharedLatent] = field(default_factory=dict)


def _spill_row(
    cache: torch.Tensor | QuantizedTensor,
    batch_idx: int,
    seq_dim: int,
    index: torch.Tensor,
) -> torch.Tensor | QuantizedTensor:
    """Extract one batch row's evicted tokens as a sequence-first payload."""
    if isinstance(cache, QuantizedTensor):
        one = cache.index_select(0, torch.tensor([batch_idx], device=cache.data.device))
        picked = one.gather(seq_dim, index[None, :])
        data = picked.data.squeeze(0)
        scale = picked.scale.squeeze(0)
        if seq_dim > 1:
            data = data.transpose(0, seq_dim - 1).contiguous()
            scale = scale.transpose(0, seq_dim - 1).contiguous()
        return QuantizedTensor(data, scale, picked.bits)
    row = cache[batch_idx].index_select(seq_dim - 1, index)
    if seq_dim > 1:
        row = row.transpose(0, seq_dim - 1)
    return row.contiguous()


# ---------------------------------------------------------------------------
# Attention layers


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, run_indexer: bool = True):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.cache_budget = cfg.cache_budget
        self.cache_window = cfg.cache_window
        self.kv_bits = cfg.kv_bits
        self.sparse_block_size = cfg.sparse_block_size
        self.sparse_topk = cfg.sparse_topk_blocks
        self.sparse_local = cfg.sparse_local_blocks
        self.sparse_selector = cfg.sparse_selector
        self.sparse_beam_width = cfg.sparse_beam_width
        self.sparse_branching = cfg.sparse_branching
        self.sparse_top_p = cfg.sparse_top_p
        self.reference_queries = None
        if (
            cfg.sparse_selector == "hierarchical"
            and cfg.sparse_ref_queries > 0
        ):
            self.reference_queries = nn.Parameter(
                torch.randn(cfg.n_heads, cfg.sparse_ref_queries, cfg.head_dim) * 0.02
            )
        self.run_indexer = run_indexer
        self.host_prefetch_k = cfg.host_prefetch_k
        self.host_store = HostKVStore(cfg.host_blocks) if cfg.host_paging else None
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

    def _project_kv(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden.shape
        k = self.k_proj(hidden).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: LayerKVCache | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        memory: MemoryState | None = None,
        position_ids: torch.Tensor | None = None,
        index_state: IndexState | None = None,
    ) -> tuple[torch.Tensor, LayerKVCache | None]:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self._project_kv(x)
        q, k = apply_rope(q, k, cos, sin)

        if (
            self.host_store is not None
            and self.host_prefetch_k
            and past is not None
            and len(self.host_store)
        ):
            repeat = self.n_heads // self.n_kv_heads
            grouped_q = q.reshape(
                bsz, self.n_kv_heads, repeat, seq_len, self.head_dim
            ).amax(dim=2)
            for b in range(bsz):
                self.host_store.prefetch(
                    grouped_q[b, :, -1].reshape(-1), top_k=self.host_prefetch_k
                )

        bits = self.kv_bits if use_cache else 16
        k_new = maybe_quantize(k, bits)
        v_new = maybe_quantize(v, bits)

        if past is not None:
            if seq_len != 1 and past.budget > 0:
                raise ValueError("multi-token verification requires an unpruned cache")
            k_stored = cat_cache(past.k, k_new, dim=2)
            v_stored = cat_cache(past.v, v_new, dim=2)
            score = torch.cat(
                (past.score, torch.zeros(bsz, seq_len, device=x.device, dtype=past.score.dtype)),
                dim=1,
            )
        else:
            k_stored, v_stored = k_new, v_new
            score = torch.zeros(bsz, seq_len, device=x.device, dtype=torch.float32)

        k_text = dequantize(k_stored, q.dtype)
        v_text = dequantize(v_stored, q.dtype)

        if memory is not None:
            mem_k, mem_v = self._project_kv(memory.tokens)
            k_all = torch.cat((mem_k, k_text), dim=2)
            v_all = torch.cat((mem_v, v_text), dim=2)
        else:
            k_all, v_all = k_text, v_text

        mem_len = k_all.shape[2] - k_text.shape[2]
        attn_mask = causal_validity_mask(
            bsz,
            seq_len,
            k_text.shape[2],
            mem_len,
            None if past is None else past.length,
            attention_mask,
            None if memory is None else memory.mask,
            x.device,
        )
        use_sparse = (
            self.sparse_topk > 0
            and past is None
            and attention_mask is None
        )
        if use_sparse:
            repeat = self.n_heads // self.n_kv_heads
            k_sparse = k_text.repeat_interleave(repeat, dim=1) if repeat > 1 else k_text
            v_sparse = v_text.repeat_interleave(repeat, dim=1) if repeat > 1 else v_text
            prefix_k = prefix_v = prefix_mask = None
            if memory is not None:
                mem_k, mem_v = self._project_kv(memory.tokens)
                prefix_k = mem_k.repeat_interleave(repeat, dim=1) if repeat > 1 else mem_k
                prefix_v = mem_v.repeat_interleave(repeat, dim=1) if repeat > 1 else mem_v
                prefix_mask = memory.mask
            shared = None
            if index_state is not None and not self.run_indexer:
                shared = index_state.indices
            if self.sparse_selector == "hierarchical":
                indices = select_blocks_hierarchical(
                    q,
                    k_sparse,
                    self.sparse_block_size,
                    self.sparse_topk,
                    self.sparse_local,
                    shared_indices=shared,
                    beam_width=self.sparse_beam_width,
                    branching=self.sparse_branching,
                    reference_queries=self.reference_queries,
                    top_p=self.sparse_top_p,
                )
            else:
                indices = select_blocks(
                    q,
                    k_sparse,
                    self.sparse_block_size,
                    self.sparse_topk,
                    self.sparse_local,
                    shared_indices=shared,
                )
            if index_state is not None and self.run_indexer:
                index_state.indices = indices
            y = block_sparse_attention(
                q,
                k_sparse,
                v_sparse,
                block_size=self.sparse_block_size,
                topk_blocks=self.sparse_topk,
                local_blocks=self.sparse_local,
                indices=indices,
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                prefix_mask=prefix_mask,
            )
        else:
            y = grouped_sdpa(
                q, k_all, v_all, self.n_heads, self.n_kv_heads, attn_mask, past is None
            )

        present = None
        if use_cache:
            score = accumulated_score(q[:, :, -1], k_text, score, self.n_kv_heads)
            keep = eviction_indices(score, self.cache_budget, self.cache_window)
            if keep is not None:
                if self.host_store is not None:
                    total = k_stored.shape[2]
                    for b in range(bsz):
                        evicted = torch.ones(total, dtype=torch.bool, device=x.device)
                        evicted[keep[b]] = False
                        index = evicted.nonzero(as_tuple=False).squeeze(1)
                        if index.numel():
                            self.host_store.put(
                                (
                                    _spill_row(k_stored, b, 2, index),
                                    _spill_row(v_stored, b, 2, index),
                                )
                            )
                k_stored = gather_cache(k_stored, 2, keep)
                v_stored = gather_cache(v_stored, 2, keep)
                score = score.gather(1, keep)
            present = LayerKVCache(
                k=cache_detach(k_stored),
                v=cache_detach(v_stored),
                score=score,
                budget=self.cache_budget,
                window=self.cache_window,
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(y), present


class LatentAttention(nn.Module):
    """MLA-style attention: the cache holds a KV latent, not K and V.

    K/V are reconstructed on read. RoPE is applied to the reconstructed keys
    using their stored absolute positions, which keeps the incremental path
    exactly equivalent to a full forward. Supports block-sparse prefill,
    quantized/paged caches, and cross-layer latent sharing (``KVShareState``).
    """

    def __init__(self, cfg: ModelConfig, run_indexer: bool = True):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.latent_dim = cfg.kv_latent_dim
        self.cache_budget = cfg.cache_budget
        self.cache_window = cfg.cache_window
        self.kv_bits = cfg.kv_bits
        self.sparse_block_size = cfg.sparse_block_size
        self.sparse_topk = cfg.sparse_topk_blocks
        self.sparse_local = cfg.sparse_local_blocks
        self.sparse_selector = cfg.sparse_selector
        self.sparse_beam_width = cfg.sparse_beam_width
        self.sparse_branching = cfg.sparse_branching
        self.sparse_top_p = cfg.sparse_top_p
        self.run_indexer = run_indexer
        self.host_prefetch_k = cfg.host_prefetch_k
        self.reference_queries = None
        if cfg.sparse_selector == "hierarchical" and cfg.sparse_ref_queries > 0:
            self.reference_queries = nn.Parameter(
                torch.randn(cfg.n_heads, cfg.sparse_ref_queries, cfg.head_dim) * 0.02
            )
        self.host_store = HostKVStore(cfg.host_blocks) if cfg.host_paging else None
        self.register_buffer(
            "inv_freq", rope_frequencies(cfg.head_dim, cfg.rope_theta), persistent=False
        )
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.kv_down = nn.Linear(cfg.d_model, cfg.kv_latent_dim, bias=False)
        self.k_up = nn.Linear(cfg.kv_latent_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_up = nn.Linear(cfg.kv_latent_dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

    def _up(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = c.shape
        k = self.k_up(c).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(c).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def _rotated_kv(
        self,
        c_stored: torch.Tensor | QuantizedTensor,
        pos_all: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c_all = dequantize(c_stored, dtype)
        k_text, v_text = self._up(c_all)
        cos_k, sin_k = rope_embeddings(pos_all, self.inv_freq, dtype)
        k_text = k_text * cos_k[:, None] + rotate_half(k_text) * sin_k[:, None]
        return k_text, v_text

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: LatentKVCache | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        memory: MemoryState | None = None,
        position_ids: torch.Tensor | None = None,
        index_state: IndexState | None = None,
        share_state: KVShareState | None = None,
        share_key: int | None = None,
        share_anchor: bool = True,
    ) -> tuple[torch.Tensor, LatentKVCache | None]:
        bsz, seq_len, _ = x.shape

        shared = share_state is not None and not share_anchor
        shared_past_len = 0
        if shared:
            if share_key is None or share_key not in share_state.latents:
                raise ValueError(
                    "cross-layer KV sharing requires the anchor layer to run first"
                )
            entry = share_state.latents[share_key]
            c_stored = entry.c
            pos_all = entry.pos
            shared_past_len = max(0, c_stored.shape[1] - seq_len)
            score = None
            k_text, v_text = self._rotated_kv(c_stored, pos_all, x.dtype)
        else:
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            q = apply_rope_single(q, cos, sin)

            c_new = maybe_quantize(self.kv_down(x), self.kv_bits if use_cache else 16)
            if position_ids is None:
                offset = past.length if past is not None else 0
                new_pos = torch.arange(offset, offset + seq_len, device=x.device).expand(bsz, -1)
            else:
                new_pos = position_ids.to(x.device)[None, :].expand(bsz, -1)

            if past is not None:
                if seq_len != 1 and past.budget > 0:
                    raise ValueError("multi-token verification requires an unpruned cache")
                c_stored = cat_cache(past.c, c_new, dim=1)
                pos_all = torch.cat((past.pos, new_pos), dim=1)
                score = torch.cat(
                    (
                        past.score,
                        torch.zeros(bsz, seq_len, device=x.device, dtype=past.score.dtype),
                    ),
                    dim=1,
                )
            else:
                c_stored = c_new
                pos_all = new_pos
                score = torch.zeros(bsz, seq_len, device=x.device, dtype=torch.float32)

            k_text, v_text = self._rotated_kv(c_stored, pos_all, x.dtype)

            if (
                self.host_store is not None
                and self.host_prefetch_k
                and past is not None
                and len(self.host_store)
            ):
                last = c_stored.shape[1] - 1
                last_index = torch.full((bsz, 1), last, dtype=torch.long, device=x.device)
                c_last = dequantize(gather_cache(c_stored, 1, last_index), x.dtype)
                for b in range(bsz):
                    self.host_store.prefetch(
                        c_last[b, 0].reshape(-1), top_k=self.host_prefetch_k
                    )

        if shared:
            # Non-anchor layers reuse the anchor's q from their own projection.
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            q = apply_rope_single(q, cos, sin)
            if past is not None:
                raise ValueError("non-anchor shared layers must not own a cache")

        if memory is not None:
            c_mem = self.kv_down(memory.tokens)
            mem_k, mem_v = self._up(c_mem)
            k_all = torch.cat((mem_k, k_text), dim=2)
            v_all = torch.cat((mem_v, v_text), dim=2)
        else:
            k_all, v_all = k_text, v_text

        mem_len = k_all.shape[2] - k_text.shape[2]
        shared_decode = shared and shared_past_len > 0
        attn_mask = causal_validity_mask(
            bsz,
            seq_len,
            c_stored.shape[1],
            mem_len,
            shared_past_len if shared_decode else (None if past is None else past.length),
            attention_mask,
            None if memory is None else memory.mask,
            x.device,
        )

        use_sparse = (
            self.sparse_topk > 0
            and past is None
            and not shared_decode
            and attention_mask is None
        )
        if use_sparse:
            repeat = self.n_heads // self.n_kv_heads
            k_sparse = k_text.repeat_interleave(repeat, dim=1) if repeat > 1 else k_text
            v_sparse = v_text.repeat_interleave(repeat, dim=1) if repeat > 1 else v_text
            prefix_k = prefix_v = prefix_mask = None
            if memory is not None:
                mem_k, mem_v = self._up(self.kv_down(memory.tokens))
                prefix_k = mem_k.repeat_interleave(repeat, dim=1) if repeat > 1 else mem_k
                prefix_v = mem_v.repeat_interleave(repeat, dim=1) if repeat > 1 else mem_v
                prefix_mask = memory.mask
            shared_indices = None
            if index_state is not None and not self.run_indexer:
                shared_indices = index_state.indices
            if self.sparse_selector == "hierarchical":
                indices = select_blocks_hierarchical(
                    q,
                    k_sparse,
                    self.sparse_block_size,
                    self.sparse_topk,
                    self.sparse_local,
                    shared_indices=shared_indices,
                    beam_width=self.sparse_beam_width,
                    branching=self.sparse_branching,
                    reference_queries=self.reference_queries,
                    top_p=self.sparse_top_p,
                )
            else:
                indices = select_blocks(
                    q,
                    k_sparse,
                    self.sparse_block_size,
                    self.sparse_topk,
                    self.sparse_local,
                    shared_indices=shared_indices,
                )
            if index_state is not None and self.run_indexer:
                index_state.indices = indices
            y = block_sparse_attention(
                q,
                k_sparse,
                v_sparse,
                block_size=self.sparse_block_size,
                topk_blocks=self.sparse_topk,
                local_blocks=self.sparse_local,
                indices=indices,
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                prefix_mask=prefix_mask,
            )
        else:
            y = grouped_sdpa(
                q,
                k_all,
                v_all,
                self.n_heads,
                self.n_kv_heads,
                attn_mask,
                past is None and not shared_decode,
            )

        present = None
        if use_cache and not shared:
            score = accumulated_score(q[:, :, -1], k_text, score, self.n_kv_heads)
            keep = eviction_indices(score, self.cache_budget, self.cache_window)
            if keep is not None:
                if self.host_store is not None:
                    total = c_stored.shape[1]
                    for b in range(bsz):
                        evicted = torch.ones(total, dtype=torch.bool, device=x.device)
                        evicted[keep[b]] = False
                        index = evicted.nonzero(as_tuple=False).squeeze(1)
                        if index.numel():
                            self.host_store.put(
                                (
                                    _spill_row(c_stored, b, 1, index),
                                    pos_all[b].index_select(0, index),
                                )
                            )
                c_stored = gather_cache(c_stored, 1, keep)
                pos_all = pos_all.gather(1, keep)
                score = score.gather(1, keep)
            present = LatentKVCache(
                c=cache_detach(c_stored),
                pos=pos_all,
                score=score,
                budget=self.cache_budget,
                window=self.cache_window,
            )

        if share_state is not None and share_anchor:
            if use_cache:
                assert present is not None
                share_state.latents[share_key] = SharedLatent(present.c, present.pos)
            else:
                share_state.latents[share_key] = SharedLatent(
                    cache_detach(c_stored), pos_all
                )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(y), present
