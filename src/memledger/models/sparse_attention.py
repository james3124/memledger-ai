"""Block-sparse causal attention with cross-layer index reuse.

Two selectors are available:

- ``select_blocks`` scores every block pair (simple, but selection remains
  quadratic in the number of blocks);
- ``select_blocks_hierarchical`` beam-searches a tree of compressed key-block
  summaries, avoiding all-pairs block scoring.

``IndexState`` lets one layer compute the selection and later layers reuse it,
following the GLM-5 diagram (indexer in some layers, index reuse in the rest).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class IndexState:
    indices: torch.Tensor | None = None


def select_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    shared_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return (B, H, Nq, K) key-block ids, -1 for invalid slots."""
    if q.shape != k.shape:
        raise ValueError("q and k must have the same shape")
    if block_size <= 0 or topk_blocks < 0 or local_blocks < 0:
        raise ValueError("invalid block parameters")
    bsz, heads, seq_len, dim = q.shape
    n_blocks = math.ceil(seq_len / block_size)

    if shared_indices is not None:
        if tuple(shared_indices.shape[:3]) != (bsz, heads, n_blocks):
            raise ValueError("shared indices do not match this layer")
        return shared_indices

    pad = (-seq_len) % block_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
    total = q.shape[2]
    n_blocks = total // block_size
    dim = q.shape[-1]

    q_blocks = q.view(bsz, heads, n_blocks, block_size, dim).mean(dim=3)
    k_blocks = k.view(bsz, heads, n_blocks, block_size, dim).mean(dim=3)
    scores = torch.einsum("bhnd,bhmd->bhnm", q_blocks, k_blocks) / math.sqrt(dim)

    index = torch.arange(n_blocks, device=q.device)
    allowed = index[None, :] <= index[:, None]  # (Nq, Nk) causal
    scores = scores.masked_fill(~allowed[None, None], float("-inf"))

    local_start = (index - local_blocks + 1).clamp(min=0)
    local = (index[None, :] >= local_start[:, None]) & allowed
    priority = scores.masked_fill(local[None, None], float("inf"))

    k_total = min(topk_blocks + local_blocks, n_blocks)
    selected = priority.topk(k_total, dim=-1).indices
    values = scores.gather(-1, selected)
    return selected.masked_fill(~torch.isfinite(values), -1)


def select_blocks_hierarchical(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    topk_blocks: int,
    local_blocks: int,
    shared_indices: torch.Tensor | None = None,
    beam_width: int = 8,
    branching: int = 2,
    reference_queries: torch.Tensor | None = None,
    top_p: float = 0.0,
) -> torch.Tensor:
    """Select key blocks by beam-searching a hierarchy of key summaries.

    With ``reference_queries`` of shape `(H, R, D)`, summaries are ZHA-style
    tangent keys: for each reference, an attention-weighted key sum plus the
    log-sum-exp bias needed to approximate chunk attention mass.

    Returns the same `(B, H, Nq, K)` layout as :func:`select_blocks`. Nodes
    that partially overlap the causal boundary are always expanded, so no
    future block is selected.
    """
    if q.shape != k.shape:
        raise ValueError("q and k must have the same shape")
    if block_size <= 0 or topk_blocks < 0 or local_blocks < 0 or beam_width < 1:
        raise ValueError("invalid block-selection parameters")
    if branching < 2:
        raise ValueError("branching must be at least 2")
    if not 0.0 <= top_p <= 1.0:
        raise ValueError("top_p must be in [0, 1]")
    if reference_queries is not None and reference_queries.shape != (
        q.shape[1],
        reference_queries.shape[1],
        q.shape[3],
    ):
        raise ValueError("reference_queries must have shape (H, R, D)")
    bsz, heads, seq_len, dim = q.shape
    n_blocks = math.ceil(seq_len / block_size)
    if shared_indices is not None:
        if tuple(shared_indices.shape[:3]) != (bsz, heads, n_blocks):
            raise ValueError("shared indices do not match this layer")
        return shared_indices

    pad = (-seq_len) % block_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
    n_blocks = q.shape[2] // block_size
    q_blocks = q.view(bsz, heads, n_blocks, block_size, dim).mean(dim=3)
    leaf_summaries = k.view(bsz, heads, n_blocks, block_size, dim).mean(dim=3)

    scale = math.sqrt(dim)
    if reference_queries is None:
        levels: list = [leaf_summaries]
        while levels[-1].shape[2] > 1:
            current = levels[-1]
            count = current.shape[2]
            parent_count = math.ceil(count / branching)
            padded_count = parent_count * branching
            if padded_count > count:
                current = torch.cat(
                    (current, current[:, :, -1:].expand(-1, -1, padded_count - count, -1)),
                    dim=2,
                )
            levels.append(
                current.view(bsz, heads, parent_count, branching, dim).mean(dim=3)
            )
    else:
        refs = reference_queries.to(device=q.device, dtype=q.dtype)
        levels = []
        level = 0
        while True:
            span_blocks = branching**level
            span_tokens = span_blocks * block_size
            node_count = math.ceil(n_blocks / span_blocks)
            total_tokens = node_count * span_tokens
            tokens = k
            if tokens.shape[2] < total_tokens:
                tokens = F.pad(
                    tokens,
                    (0, 0, 0, total_tokens - tokens.shape[2]),
                    mode="replicate",
                )
            grouped = tokens.view(bsz, heads, node_count, span_tokens, dim)
            scores = torch.einsum("hrd,bhntd->bhnrt", refs, grouped) / scale
            weights = torch.softmax(scores, dim=-1)
            tangent_keys = torch.einsum("bhnrt,bhntd->bhnrd", weights, grouped)
            biases = torch.logsumexp(scores, dim=-1) - (
                torch.einsum("hrd,bhnrd->bhnr", refs, tangent_keys) / scale
            )
            levels.append((tangent_keys, biases))
            if node_count == 1:
                break
            level += 1

    width = min(topk_blocks + local_blocks, n_blocks)
    effective_beam = max(beam_width, width, 1)
    result = torch.full((bsz, heads, n_blocks, width), -1, dtype=torch.long, device=q.device)

    def node_range(level: int, node: int) -> tuple[int, int]:
        span = branching**level
        start = node * span
        return start, min(start + span, n_blocks)

    for b in range(bsz):
        for h in range(heads):
            if reference_queries is None:
                summaries = [level[b, h] for level in levels]
            else:
                summaries = [(level[0][b, h], level[1][b, h]) for level in levels]

            def level_count(level: int) -> int:
                entry = summaries[level]
                return entry.shape[0] if reference_queries is None else entry[0].shape[0]

            def node_score(level: int, node: int, query: torch.Tensor) -> float:
                if reference_queries is None:
                    return float(
                        (query * summaries[level][node]).sum().detach() / scale
                    )
                tangent_keys, biases = summaries[level][0][node], summaries[level][1][node]
                scores = (query * tangent_keys).sum(dim=-1).detach() / scale + biases
                return float(scores.max())
            for query_block in range(n_blocks):
                local_start = max(0, query_block - local_blocks + 1) if local_blocks else query_block + 1
                local = list(range(local_start, query_block + 1)) if local_blocks else []
                local_set = set(local)
                chosen: list[int] = []

                if topk_blocks > 0:
                    query = q_blocks[b, h, query_block]
                    frontier = [0]
                    level = len(summaries) - 1
                    while level > 0:
                        child_level = level - 1
                        scored: list[tuple[float, int]] = []
                        partial: list[int] = []
                        for node in frontier:
                            child_start = node * branching
                            child_stop = min(
                                (node + 1) * branching, level_count(child_level)
                            )
                            for child in range(child_start, child_stop):
                                start, end = node_range(child_level, child)
                                if start > query_block:
                                    continue
                                if end - 1 > query_block:
                                    partial.append(child)
                                else:
                                    scored.append(
                                        (node_score(child_level, child, query), child)
                                    )
                        scored.sort(key=lambda item: item[0], reverse=True)
                        keep = effective_beam
                        if top_p > 0 and scored:
                            probs = torch.softmax(
                                torch.tensor(
                                    [score for score, _child in scored],
                                    dtype=torch.float32,
                                ),
                                dim=0,
                            )
                            cumulative = 0.0
                            keep = 0
                            for prob in probs.tolist():
                                cumulative += float(prob)
                                keep += 1
                                if cumulative >= top_p:
                                    break
                            keep = min(max(keep, 1), effective_beam)
                        frontier = [child for _score, child in scored[:keep]]
                        frontier.extend(partial)
                        frontier = list(dict.fromkeys(frontier))
                        level = child_level

                    leaf_scores = []
                    for leaf in frontier:
                        if leaf > query_block or leaf in local_set:
                            continue
                        leaf_scores.append((node_score(0, leaf, query), leaf))
                    leaf_scores.sort(key=lambda item: item[0], reverse=True)
                    chosen = [leaf for _score, leaf in leaf_scores[:topk_blocks]]

                selected = (chosen + local)[:width]
                if selected:
                    result[b, h, query_block, : len(selected)] = torch.tensor(
                        selected, dtype=torch.long, device=q.device
                    )
    return result


def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 64,
    topk_blocks: int = 4,
    local_blocks: int = 1,
    indices: torch.Tensor | None = None,
    prefix_k: torch.Tensor | None = None,
    prefix_v: torch.Tensor | None = None,
    prefix_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal block-sparse attention; q, k, v are (B, H, T, D).

    ``prefix_k`` / ``prefix_v`` (B, H, M, D) are always-visible memory slots,
    with an optional (B, M) validity mask. They share one softmax with the
    selected text blocks.
    """
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError("q, k, v must have the same shape")
    if (prefix_k is None) != (prefix_v is None):
        raise ValueError("prefix_k and prefix_v must be given together")
    if prefix_k is not None:
        if prefix_k.shape != prefix_v.shape or prefix_k.shape[:2] != (q.shape[0], q.shape[1]):
            raise ValueError("prefix shapes must match (B, H, M, D)")
        if prefix_mask is not None and tuple(prefix_mask.shape) != (
            prefix_k.shape[0],
            prefix_k.shape[2],
        ):
            raise ValueError("prefix_mask must be (B, M)")

    bsz, heads, seq_len, dim = q.shape
    if indices is None:
        indices = select_blocks(q, k, block_size, topk_blocks, local_blocks)

    pad = (-seq_len) % block_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    total = q.shape[2]
    n_blocks = total // block_size
    if tuple(indices.shape[:3]) != (bsz, heads, n_blocks):
        raise ValueError("indices do not match the sequence")

    q_blocks = q.view(bsz, heads, n_blocks, block_size, dim)
    k_blocks = k.view(bsz, heads, n_blocks, block_size, dim)
    v_blocks = v.view(bsz, heads, n_blocks, block_size, dim)
    n_selected = indices.shape[-1]
    positions = torch.arange(block_size, device=q.device)
    within = positions[:, None] >= positions[None, :]  # (Cq, Ck)
    out = q.new_zeros(bsz, heads, total, dim)

    for i in range(n_blocks):
        ids = indices[:, :, i]
        valid = ids >= 0
        safe = ids.clamp(min=0)
        gather_index = safe[..., None, None].expand(-1, -1, -1, block_size, dim)
        k_selected = k_blocks.gather(2, gather_index).reshape(
            bsz, heads, n_selected * block_size, dim
        )
        v_selected = v_blocks.gather(2, gather_index).reshape(
            bsz, heads, n_selected * block_size, dim
        )

        mask = (safe < i)[..., None, None] | (
            (safe == i)[..., None, None] & within[None, None]
        )
        mask = (mask & valid[..., None, None]).permute(0, 1, 3, 2, 4).reshape(
            bsz, heads, block_size, n_selected * block_size
        )

        if prefix_k is not None:
            k_selected = torch.cat((prefix_k, k_selected), dim=2)
            v_selected = torch.cat((prefix_v, v_selected), dim=2)
            if prefix_mask is not None:
                memory_mask = prefix_mask.bool()[:, None, None, :].expand(
                    bsz, heads, block_size, prefix_k.shape[2]
                )
            else:
                memory_mask = torch.ones(
                    bsz,
                    heads,
                    block_size,
                    prefix_k.shape[2],
                    dtype=torch.bool,
                    device=q.device,
                )
            mask = torch.cat((memory_mask, mask), dim=-1)

        out[:, :, i * block_size : (i + 1) * block_size] = F.scaled_dot_product_attention(
            q_blocks[:, :, i], k_selected, v_selected, attn_mask=mask
        )

    return out[:, :, :seq_len]
