"""Decoder-only backbone with the first memory-hierarchy components.

v1 combines:
- dense GQA attention with RoPE and a bounded, importance-pruned KV cache,
- gated linear-attention layers with a fixed-size recurrent state,
- an external-memory prefix read through the ordinary attention projections.

The remaining pieces (latent KV, quantization, host paging) plug in behind the
same interfaces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .attention import (
    CausalSelfAttention,
    KVShareState,
    LatentAttention,
    LatentKVCache,
    LayerKVCache,
    rope_embeddings,
    rope_frequencies,
)
from .config import ModelConfig
from .feedforward import SwiGLU
from .linear_attention import GLAState, GatedLinearAttention
from .looping import DampGate
from .memory import MemoryState
from .norm import RMSNorm
from .opmech import ConsolidationScheduler, OrderGapStopper
from .sparse_attention import IndexState


@dataclass
class LMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: "Past | None" = None
    hidden_states: "tuple[torch.Tensor, ...] | None" = None


@dataclass
class Past:
    """Per-layer cache plus the absolute number of tokens seen so far."""

    layers: tuple[LayerKVCache | LatentKVCache | GLAState | None, ...]
    length: int

    def truncate(self, length: int) -> "Past":
        """Cut the cache back to an absolute length (unpruned attention only)."""
        if not 0 < length <= self.length:
            raise ValueError("length out of range")
        layers = []
        for layer in self.layers:
            if layer is None:
                layers.append(None)
            elif isinstance(layer, (LayerKVCache, LatentKVCache)):
                layers.append(layer.truncate(length))
            else:
                raise ValueError("cannot truncate a recurrent state")
        return Past(tuple(layers), length)

    def clone(self) -> "Past":
        layers = []
        for layer in self.layers:
            if layer is None:
                layers.append(None)
            elif isinstance(layer, (LayerKVCache, LatentKVCache)):
                layers.append(layer.clone())
            elif isinstance(layer, GLAState):
                layers.append(GLAState(layer.s.clone()))
            else:
                raise TypeError(f"cannot clone {type(layer)}")
        return Past(tuple(layers), self.length)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        use_linear: bool,
        run_indexer: bool = True,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.use_linear = use_linear
        self.mixer_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        if use_linear:
            self.mixer = GatedLinearAttention(
                cfg,
                sensitivity=cfg.gla_layer_sensitivity(layer_idx),
                timescales=cfg.gla_head_timescales(),
            )
        elif cfg.kv_latent_dim > 0:
            self.mixer = LatentAttention(cfg, run_indexer=run_indexer)
        else:
            self.mixer = CausalSelfAttention(cfg, run_indexer=run_indexer)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: LayerKVCache | LatentKVCache | GLAState | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        memory: MemoryState | None = None,
        position_ids: torch.Tensor | None = None,
        index_state: IndexState | None = None,
        share_state: KVShareState | None = None,
        share_key: int | None = None,
        share_anchor: bool = True,
    ) -> tuple[torch.Tensor, LayerKVCache | LatentKVCache | GLAState | None]:
        hidden = self.mixer_norm(x)
        if self.use_linear:
            mixed, present = self.mixer(hidden, past, use_cache)
        elif isinstance(self.mixer, LatentAttention):
            mixed, present = self.mixer(
                hidden,
                cos,
                sin,
                past,
                use_cache,
                attention_mask,
                memory,
                position_ids,
                index_state,
                share_state=share_state,
                share_key=share_key,
                share_anchor=share_anchor,
            )
        else:
            mixed, present = self.mixer(
                hidden,
                cos,
                sin,
                past,
                use_cache,
                attention_mask,
                memory,
                position_ids,
                index_state,
            )
        x = x + mixed
        x = x + self.mlp(self.mlp_norm(x))
        return x, present


class MemLedgerLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    cfg,
                    use_linear=cfg.linear_attention_every > 0
                    and (i + 1) % cfg.linear_attention_every == 0,
                    run_indexer=(i % cfg.index_every == 0),
                    layer_idx=i,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.loop_start, self.loop_end = cfg.loop_bounds()
        self.damp_gates = nn.ModuleList(
            [
                DampGate(cfg.d_model, cfg.norm_eps)
                for _ in range(
                    sum(max(0, passes - 1) for _s, _e, passes in cfg.loop_plan())
                )
            ]
        )
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.register_buffer(
            "inv_freq", rope_frequencies(cfg.head_dim, cfg.rope_theta), persistent=False
        )
        self.apply(self._init_weights)
        if cfg.gla_init_mode == "dami":
            for layer in self.layers:
                if isinstance(layer.mixer, GatedLinearAttention):
                    # _init_weights reset the gate weights, so scale once more.
                    layer.mixer._dami_applied = False
                    layer.mixer.apply_dami_initialization(
                        layer.mixer.dami_sensitivity,
                        layer.mixer.dami_timescales,
                    )

    def loop_application_count(self, passes_override: int | None = None) -> int:
        total = 0
        current = 0
        for start, end, passes in self.cfg.loop_plan(passes_override):
            total += (start - current) + passes * (end - start)
            current = end
        return total + (self.cfg.n_layers - current)

    def pass_end_hidden_indices(
        self, passes_override: int | None = None
    ) -> tuple[int, ...]:
        """Hidden-state indices at the end of each loop pass (embedding is 0)."""
        indices: list[int] = []
        applications = 0
        current = 0
        for start, end, passes in self.cfg.loop_plan(passes_override):
            applications += start - current
            for _ in range(passes):
                applications += end - start
                indices.append(applications)
            current = end
        return tuple(indices)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: Past | None = None,
        use_cache: bool = False,
        attention_mask: torch.Tensor | None = None,
        memory: MemoryState | None = None,
        output_hidden_states: bool = False,
        loop_passes_override: int | None = None,
    ) -> LMOutput:
        bsz, seq_len = input_ids.shape
        offset = 0 if past_key_values is None else past_key_values.length
        if offset + seq_len > self.cfg.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        expected_applications = self.loop_application_count(loop_passes_override)
        if past_key_values is not None and len(past_key_values.layers) != expected_applications:
            raise ValueError("past_key_values does not match the layer applications")
        if attention_mask is not None:
            expected = (bsz, offset + seq_len)
            if tuple(attention_mask.shape) != expected:
                raise ValueError(
                    f"attention_mask must be {expected}, got {tuple(attention_mask.shape)}"
                )

        positions = torch.arange(offset, offset + seq_len, device=input_ids.device)
        cos, sin = rope_embeddings(positions, self.inv_freq, self.tok_emb.weight.dtype)

        x = self.tok_emb(input_ids)
        hidden_states: list[torch.Tensor] = [x] if output_hidden_states else []
        index_state = (
            IndexState()
            if self.cfg.sparse_topk_blocks > 0 and past_key_values is None
            else None
        )
        presents: list[LayerKVCache | LatentKVCache | GLAState | None] = []
        # A pruned cache no longer aligns with absolute positions, so the
        # key-validity mask is only meaningful on the prefill pass.
        layer_mask = attention_mask if past_key_values is None else None

        cache_slot = 0
        share_state = (
            KVShareState() if self.cfg.kv_share_layers > 1 else None
        )

        def apply_layer(index: int, current: torch.Tensor) -> torch.Tensor:
            nonlocal cache_slot
            layer_past = (
                None if past_key_values is None else past_key_values.layers[cache_slot]
            )
            cache_slot += 1
            share_key = None
            share_anchor = True
            if share_state is not None:
                share_key = (index // self.cfg.kv_share_layers) * self.cfg.kv_share_layers
                share_anchor = index == share_key
                if not share_anchor:
                    layer_past = None
            updated, present = self.layers[index](
                current,
                cos,
                sin,
                layer_past,
                use_cache,
                layer_mask,
                memory,
                positions,
                index_state,
                share_state=share_state,
                share_key=share_key,
                share_anchor=share_anchor,
            )
            presents.append(present)
            if output_hidden_states:
                hidden_states.append(updated)
            return updated

        segments = self.cfg.loop_plan(loop_passes_override)
        current_layer = 0
        gate_idx = 0
        opmech_active = self.cfg.opmech_enabled and not use_cache
        for start, end, passes in segments:
            for i in range(current_layer, start):
                x = apply_layer(i, x)
            use_opmech = opmech_active and passes > 1
            stopper = (
                OrderGapStopper(self.cfg.opmech_eps, window=self.cfg.opmech_window)
                if use_opmech
                else None
            )
            scheduler = (
                ConsolidationScheduler(cost=self.cfg.opmech_cost)
                if use_opmech and self.cfg.opmech_cost > 0
                else None
            )
            for pass_idx in range(passes):
                pass_input = x
                for i in range(start, end):
                    x = apply_layer(i, x)
                if pass_idx < passes - 1:
                    continue_passes = True
                    if use_opmech:
                        # OpMech order gap proxy: normalized hidden-state change
                        # across one refinement pass.
                        reference = pass_input.detach().float()
                        delta = x.detach().float() - reference
                        denom = reference.pow(2).mean().sqrt().clamp_min(1e-8)
                        gap = float(delta.pow(2).mean().sqrt() / denom)
                        settled = stopper.update(gap)
                        consolidated = (
                            scheduler.update(gap) if scheduler is not None else False
                        )
                        continue_passes = not (settled or consolidated)
                    if continue_passes:
                        if self.damp_gates:
                            gate = self.damp_gates[
                                min(gate_idx, len(self.damp_gates) - 1)
                            ]
                            x = gate(pass_input, x)
                            gate_idx += 1
                    else:
                        break
            current_layer = end
        for i in range(current_layer, self.cfg.n_layers):
            x = apply_layer(i, x)

        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return LMOutput(
            logits=logits,
            loss=loss,
            past_key_values=Past(tuple(presents), offset + seq_len) if use_cache else None,
            hidden_states=tuple(hidden_states) if output_hidden_states else None,
        )

    def calibrate_gla_biases(self, batches: Iterable[torch.Tensor | dict]) -> None:
        """DAMI calibration: solve gate biases from real gate-input activations."""
        mixers = [
            layer.mixer
            for layer in self.layers
            if isinstance(layer.mixer, GatedLinearAttention)
        ]
        if not mixers:
            return
        batch_list = list(batches)
        if not batch_list:
            raise ValueError("at least one calibration batch is required")

        captured: list[list[tuple[torch.Tensor, torch.Tensor | None]]] = [
            [] for _ in mixers
        ]
        current_mask: list[torch.Tensor | None] = [None]

        def make_hook(index: int):
            def hook(_module, args, _output):
                captured[index].append((args[0].detach(), current_mask[0]))

            return hook

        handles = [
            mixer.gate_proj.register_forward_hook(make_hook(i))
            for i, mixer in enumerate(mixers)
        ]
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for batch in batch_list:
                    if isinstance(batch, dict):
                        ids = batch["input_ids"]
                        mask = batch.get("attention_mask")
                    else:
                        ids, mask = batch, None
                    current_mask[0] = (
                        None if mask is None else mask.detach().cpu()
                    )
                    self(ids, attention_mask=mask)
        finally:
            for handle in handles:
                handle.remove()
            self.train(was_training)

        with torch.no_grad():
            for mixer, activations in zip(mixers, captured):
                if not activations:
                    continue
                weight = mixer.gate_proj.weight.detach().cpu()
                chunks = []
                for activation, mask in activations:
                    logits = F.linear(activation.cpu(), weight, None).reshape(
                        -1, mixer.n_heads
                    )
                    if mask is not None:
                        logits = logits[mask.reshape(-1).bool()]
                    if logits.shape[0]:
                        chunks.append(logits)
                if not chunks:
                    continue
                base_logits = torch.cat(chunks, dim=0)
                biases = []
                for head, tau in enumerate(mixer.dami_timescales):
                    target = math.exp(-1.0 / float(tau))
                    values = base_logits[:, head]
                    lo, hi = -30.0, 30.0
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if float(torch.sigmoid(values + mid).mean()) < target:
                            lo = mid
                        else:
                            hi = mid
                    biases.append(0.5 * (lo + hi))
                mixer.gate_proj.bias.copy_(
                    torch.tensor(
                        biases,
                        dtype=mixer.gate_proj.bias.dtype,
                        device=mixer.gate_proj.bias.device,
                    )
                )

    def retrieve_host(self, layer_idx: int, query: torch.Tensor, top_k: int = 1):
        """Search a layer's host store and return the matching blocks."""
        if not 0 <= layer_idx < len(self.layers):
            raise IndexError("layer index out of range")
        store = getattr(self.layers[layer_idx].mixer, "host_store", None)
        if store is None:
            raise ValueError("host paging is not enabled for this layer")
        return [store.get(block_id) for block_id in store.search(query, top_k)]


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)
