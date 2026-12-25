"""Model geometry presets.

The 50M preset is the first working model: small enough to train on a single
machine, large enough that the memory-recall experiments are meaningful. The
1.5B preset is the paper target and will be added once the 50M ablation is
stable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfig:
    name: str = "custom"
    vocab_size: int = 8192
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    mlp_mult: int = 4
    max_seq_len: int = 4096
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    # Memory-hierarchy knobs. All default to the dense baseline.
    cache_budget: int = 0
    cache_window: int = 128
    linear_attention_every: int = 0
    gla_chunk_size: int = 64
    gla_gate_init: float = 4.0  # positive bias keeps the recurrent decay near 1 at init
    gla_init_mode: str = "constant"  # constant | dami
    gla_max_timescale: float = 4096.0
    sparse_block_size: int = 64
    sparse_topk_blocks: int = 0  # 0 = dense attention
    sparse_local_blocks: int = 1
    sparse_selector: str = "blocks"  # blocks | hierarchical
    sparse_beam_width: int = 8
    sparse_branching: int = 2
    sparse_ref_queries: int = 0  # >0 enables ZHA tangent summaries
    sparse_top_p: float = 0.0  # >0 enables adaptive top-p node expansion
    index_every: int = 1  # layers between indexer runs; other layers reuse indices
    kv_latent_dim: int = 0  # 0 = materialized GQA cache; >0 = latent (MLA-style) cache
    kv_share_layers: int = 1  # latent KV sharing group size (1 = per-layer cache)
    kv_bits: int = 16  # 16 = unquantized; 8, 4, or 2 = packed cache
    host_paging: bool = False  # spill evicted cache entries to host memory
    host_blocks: int = 0  # host store capacity in blocks; 0 = unbounded
    host_prefetch_k: int = 0  # >0 prefetches top-k host blocks before decode
    # OpMech consolidation control for looped passes (early settled exit).
    opmech_enabled: bool = False
    opmech_eps: float = 0.05
    opmech_window: int = 3
    opmech_cost: float = 0.2
    loop_passes: int = 1  # >1 reuses layers in [loop_start, loop_end)
    loop_start: int = 0
    loop_end: int = 0  # 0 means n_layers
    # Optional stage-wise looping: ((start, end, passes), ...), applied in order.
    loop_segments: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_layers <= 0 or self.mlp_mult <= 0:
            raise ValueError("n_layers and mlp_mult must be positive")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.cache_budget < 0 or self.cache_window < 0:
            raise ValueError("cache_budget and cache_window must be non-negative")
        if self.kv_latent_dim < 0:
            raise ValueError("kv_latent_dim must be non-negative")
        if self.kv_bits not in (2, 4, 8, 16):
            raise ValueError("kv_bits must be 2, 4, 8, or 16")
        if self.host_blocks < 0:
            raise ValueError("host_blocks must be non-negative")
        if self.host_prefetch_k < 0:
            raise ValueError("host_prefetch_k must be non-negative")
        if self.opmech_eps <= 0:
            raise ValueError("opmech_eps must be positive")
        if self.opmech_window < 1:
            raise ValueError("opmech_window must be at least 1")
        if self.opmech_cost < 0:
            raise ValueError("opmech_cost must be non-negative")
        if self.linear_attention_every < 0:
            raise ValueError("linear_attention_every must be non-negative")
        if self.gla_chunk_size <= 0:
            raise ValueError("gla_chunk_size must be positive")
        if not isinstance(self.gla_gate_init, (int, float)):
            raise ValueError("gla_gate_init must be a number")
        if self.gla_init_mode not in ("constant", "dami"):
            raise ValueError("gla_init_mode must be 'constant' or 'dami'")
        if self.gla_max_timescale < 1:
            raise ValueError("gla_max_timescale must be at least 1")
        if self.sparse_block_size <= 0:
            raise ValueError("sparse_block_size must be positive")
        if self.sparse_topk_blocks < 0 or self.sparse_local_blocks < 0:
            raise ValueError("sparse block counts must be non-negative")
        if self.kv_share_layers < 1:
            raise ValueError("kv_share_layers must be at least 1")
        if self.kv_share_layers > 1 and self.kv_latent_dim <= 0:
            raise ValueError("cross-layer KV sharing requires latent KV (kv_latent_dim > 0)")
        if self.sparse_selector not in ("blocks", "hierarchical"):
            raise ValueError("sparse_selector must be 'blocks' or 'hierarchical'")
        if self.sparse_beam_width < 1:
            raise ValueError("sparse_beam_width must be at least 1")
        if self.sparse_branching < 2:
            raise ValueError("sparse_branching must be at least 2")
        if self.sparse_ref_queries < 0:
            raise ValueError("sparse_ref_queries must be non-negative")
        if not 0.0 <= self.sparse_top_p <= 1.0:
            raise ValueError("sparse_top_p must be in [0, 1]")
        if self.index_every < 1:
            raise ValueError("index_every must be at least 1")
        if self.loop_passes < 1:
            raise ValueError("loop_passes must be at least 1")
        if not 0 <= self.loop_start < self.n_layers:
            raise ValueError("loop_start must be inside the layer range")
        if not 0 <= self.loop_end <= self.n_layers:
            raise ValueError("loop_end must be inside the layer range")
        if self.loop_end and self.loop_end <= self.loop_start:
            raise ValueError("loop_end must be after loop_start")
        previous_end = 0
        for segment in self.loop_segments:
            if len(segment) != 3:
                raise ValueError("loop segments must be (start, end, passes)")
            start, end, passes = segment
            if not 0 <= start < end <= self.n_layers:
                raise ValueError("loop segment outside the layer range")
            if passes < 1:
                raise ValueError("loop segment passes must be at least 1")
            if start < previous_end:
                raise ValueError("loop segments must be sorted and non-overlapping")
            previous_end = end

    @property
    def d_ff(self) -> int:
        return self.mlp_mult * self.d_model

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def loop_bounds(self) -> tuple[int, int]:
        return self.loop_start, self.loop_end or self.n_layers

    def loop_plan(
        self, passes_override: int | None = None
    ) -> tuple[tuple[int, int, int], ...]:
        """Effective (start, end, passes) segments in execution order."""
        if passes_override is not None and passes_override < 1:
            raise ValueError("passes_override must be at least 1")
        segments = self.loop_segments or (
            (self.loop_start, self.loop_end or self.n_layers, self.loop_passes),
        )
        if passes_override is None:
            return tuple(segments)
        return tuple((start, end, passes_override) for start, end, _ in segments)

    def gla_head_timescales(self) -> tuple[float, ...]:
        """Geometric DAMI timescales in tokens, from 1 to gla_max_timescale."""
        if self.n_heads == 1:
            return (float(self.gla_max_timescale),)
        ratio = self.gla_max_timescale ** (1.0 / (self.n_heads - 1))
        return tuple(ratio**head for head in range(self.n_heads))

    def gla_layer_sensitivity(self, layer_idx: int) -> float:
        """Low-high-low DAMI profile: 0.25 at the ends, 0.75 in the middle."""
        if not 0 <= layer_idx < self.n_layers:
            raise ValueError("layer_idx out of range")
        if self.n_layers == 1:
            return 0.75
        fraction = layer_idx / (self.n_layers - 1)
        return 0.25 + 0.5 * math.sin(math.pi * fraction)

    def parameter_count(self) -> int:
        """Closed-form parameter count; matches ``count_parameters(MemLedgerLM(cfg))``."""
        d = self.d_model
        d_ff = self.d_ff
        n_linear = self.n_layers // self.linear_attention_every if self.linear_attention_every else 0
        n_attn = self.n_layers - n_linear

        if self.kv_latent_dim > 0:
            attn = (
                2 * d * d
                + d * self.kv_latent_dim
                + 2 * self.kv_latent_dim * self.n_kv_heads * self.head_dim
            )
        else:
            attn = 2 * d * d + 2 * d * self.n_kv_heads * self.head_dim
        attn_layer = attn + 3 * d * d_ff + 2 * d
        if (
            self.sparse_selector == "hierarchical"
            and self.sparse_ref_queries > 0
        ):
            attn_layer += self.n_heads * self.sparse_ref_queries * self.head_dim
        linear_layer = (
            4 * d * d + d * self.n_heads + self.n_heads + 3 * d * d_ff + 2 * d
        )

        damp_gates = (
            sum(max(0, passes - 1) for _s, _e, passes in self.loop_plan())
            * (2 * d + 1)
        )
        return (
            self.vocab_size * d
            + n_attn * attn_layer
            + n_linear * linear_layer
            + damp_gates
            + d
        )


def preset_50m(**overrides) -> ModelConfig:
    """50M-class transformer with the shared 64K byte-level BPE vocabulary.

    The transformer geometry is unchanged; the tied 65,536 x 512 input/output
    embedding brings the total to ~79.2M parameters. That total is the honest
    count for this real tokenizer choice (50M-class backbone plus embedding).
    """
    cfg = ModelConfig(
        name="50m",
        vocab_size=65_536,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        mlp_mult=4,
        max_seq_len=4096,
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_50m_mla(**overrides) -> ModelConfig:
    """50M with a 64-dim latent KV cache instead of materialized K/V."""
    cfg = replace(preset_50m(), name="50m-mla", kv_latent_dim=64)
    return replace(cfg, **overrides) if overrides else cfg


def preset_50m_hybrid(**overrides) -> ModelConfig:
    """The 50M model with every 4th layer recurrent and a bounded KV cache."""
    cfg = replace(
        preset_50m(),
        name="50m-hybrid",
        linear_attention_every=4,
        cache_budget=2048,
        cache_window=256,
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_50m_looped(
    loop_passes: int = 2, loop_start: int = 6, loop_end: int = 12, **overrides
) -> ModelConfig:
    """50M with the second half of the layers reused for a refinement pass."""
    cfg = replace(
        preset_50m(),
        name="50m-looped",
        loop_passes=loop_passes,
        loop_start=loop_start,
        loop_end=loop_end,
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_50m_stage_looped(**overrides) -> ModelConfig:
    """50M with stage-wise looping: layers 0-5 once, layers 6-11 twice."""
    cfg = replace(
        preset_50m(),
        name="50m-stage-looped",
        loop_segments=((0, 6, 1), (6, 12, 2)),
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_tiny(**overrides) -> ModelConfig:
    """A fast config for unit tests and plumbing checks."""
    cfg = ModelConfig(
        name="tiny",
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        mlp_mult=2,
        max_seq_len=256,
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_150m(**overrides) -> ModelConfig:
    """~156M-parameter proxy model for the P0 attention-variant bake-off."""
    cfg = ModelConfig(
        name="150m",
        vocab_size=8192,
        d_model=1024,
        n_layers=9,
        n_heads=16,
        n_kv_heads=4,
        head_dim=64,
        mlp_mult=4,
        max_seq_len=2048,
    )
    return replace(cfg, **overrides) if overrides else cfg


def preset_1_5b(**overrides) -> ModelConfig:
    """1.5B-class target geometry from docs/design.md Section 13."""
    cfg = ModelConfig(
        name="1.5b",
        vocab_size=65536,
        d_model=2048,
        n_layers=24,
        n_heads=16,
        n_kv_heads=4,
        head_dim=128,
        mlp_mult=4,
        max_seq_len=4_194_304,
        kv_latent_dim=256,
        kv_share_layers=2,
    )
    return replace(cfg, **overrides) if overrides else cfg
