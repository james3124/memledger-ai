# Architecture v1

Decoder-only backbone with the first memory-hierarchy components.

```
tokens ──► embedding ──► N × DecoderLayer ──► RMSNorm ──► LM head
                             │
             ┌───────────────┴────────────────┐
             ▼                                ▼
   bounded attention                  gated linear attention
   (GQA or latent KV, RoPE,           (every k-th layer, fixed-size
    memory prefix, pruned cache)       recurrent state)
```

## Components

### 1. Attention variants (`models/attention.py`)

Both variants share the same mask, score, and eviction helpers.

**GQA (`CausalSelfAttention`)**

- Materialized K/V, grouped KV heads, RoPE, causal.
- `2 × layers × kv_heads × head_dim × dtype` bytes per token.

**Latent KV (`LatentAttention`)**

- MLA-style: the cache stores a low-rank KV latent plus absolute positions.
- K/V are reconstructed on read; RoPE is applied to the reconstructed keys from
  their stored positions, so incremental decoding is exactly equivalent to a
  full forward.
- At the 50M geometry a 64-dim latent is **4× smaller** than materialized GQA.
- With `kv_share_layers > 1`, a group of layers shares the anchor layer's
  cached latent `c` and absolute positions; non-anchor layers apply their own
  query/up/output projections and hold no cache slot of their own.
- The compute cost is higher per cached token (an up-projection and RoPE on
  every read); this is the tradeoff the quantization/paging work will refine.

**KV quantization (`models/quantization.py`)**

- Symmetric per-token (latent cache) or per-token-per-head (GQA) scales.
- Bit-packed storage: 2, 4, or 8 bits; dequantized on read.
- Applied only when caching (`use_cache=True`); training keeps fp16 KV.
- Sequence gather/concat operate on packed storage; the packed last dimension
  is never indexed.

**Shared memory read path**

- Memory tokens are projected with the same K/V projections and prepended to
  the keys/values. They are *not* written to the cache; they are recomputed from
  the current memory state each step. This is the read path for the ledger,
  sketch, and event state.
- **Key-validity mask**: padding / invalid keys are excluded. A pruned cache no
  longer aligns with absolute positions, so the mask is applied on prefill only.
- **Importance-pruned cache**: when the cache exceeds `cache_budget`, keep the
  most recent `cache_window` tokens plus the highest-scoring older tokens. The
  score is an accumulated query-key proxy (max over query heads), detached from
  the graph. Eviction is per batch row.

**Block-sparse prefill (`models/sparse_attention.py`)**

- Query blocks select the top-k key blocks by mean-pooled Q/K, plus always-local
  blocks; attention runs over the gathered blocks with an in-block causal mask.
- Memory slots are an always-visible K/V prefix in the same softmax, so the
  exact-memory bank and the local/sparse bank are unified.
- `IndexState` lets one layer run the indexer and later layers reuse its
  selected indices (`index_every`).
- Works with both materialized GQA and latent KV (`LatentAttention`).

### 2. Gated linear attention (`models/linear_attention.py`)

- Chunked, exact form of `S_t = a_t S_{t-1} + k_t v_t^T`, `o_t = q_t S_t`.
- Recurrent state per layer: `n_heads × head_dim × head_dim`.
- At inference the state is O(1) in context length: no KV cache for these layers.
- Every `linear_attention_every`-th layer (0 disables).

### 3. Memory state (`models/memory.py`)

`MemoryState(tokens, mask, sources)` carries the memory slots and their
provenance. `sources` is for citations and ablations ("ledger", "sketch",
"state").

### 4. Host paging (`models/paging.py`)

- Evicted KV blocks are written to a per-layer host store instead of being
  discarded.
- Blocks are sequence-first tensors (or packed `QuantizedTensor` values); the
  first tensor is the search key.
- `HostKVStore` supports similarity search, fetch, LRU capacity, prefetch
  warming, and byte accounting; `MemLedgerLM.retrieve_host(layer, query, top_k)`
  retrieves blocks for verification or fallback.
- Supports multiple sequence rows (one block per batch row), quantized spills,
  and a configurable `host_prefetch_k` decode-time prefetch policy.

### 5. Consolidation-expansion control (`models/opmech.py`)

Implements the core of arXiv:2605.09968:

- **Order-gap**: `Ω(θ;e) = d(Q(P_e(θ)), P_e(Q(θ)))`, plus the decision-level
  variant `Ω^π`.
- **Stopper** (eq. 24): settle when the windowed mean gap stays below ε.
- **Scheduler** (eq. 25): consolidate when the accumulated gap exceeds a cost.
- **KV adapter**: `P_e` = append, `Q` = budget prune, `π` = attention readout.
- **Forward integration**: when `opmech_enabled`, each looped refinement pass's
  normalized hidden-state change feeds the stopper and scheduler; a settled or
  consolidated segment exits remaining passes early. Cached decoding keeps the
  fixed planned pass count so `Past` alignment is unchanged.

### 6. Exact text ledger (`ledger.py`)

`TokenLedger` stores verbatim spans, int32 tokens, and raw/normalized identifier
indexes. It stores **no KV cache**: a lookup returns text, and KV for the
retrieved span is recomputed transiently. At 4M tokens the ledger is tens of MB,
while the KV for the same context is GBs.

`ledger_memory_state` turns retrieved spans into memory slots (token embeddings
plus sinusoidal positions, keeping slot order meaningful). The model reads them
through the memory prefix, so the text KV cache never stores them.

## Memory accounting (50M preset, fp16)

| Context | Full GQA KV | Latent KV (64) |
|---:|---:|---:|
| 4,096 | 24.0 MiB | 6.0 MiB |
| 32K | 192.0 MiB | 48.0 MiB |
| 128K | 768.0 MiB | 192.0 MiB |
| 1M | 6.0 GiB | 1.5 GiB |
| 4M | 24.0 GiB | 6.0 GiB |

### Full-KV reference numbers at 32K/128K

Uncompressed materialized GQA K/V in fp16 (K and V, every attention layer;
latent shaping, quantization, sparsity, and linear layers excluded). Reproduce
with `PYTHONPATH=src python3 scripts/reference_numbers.py`.

| Preset | Layers | KV heads | Head dim | Bytes/token | 32K full KV | 128K full KV |
|---|---:|---:|---:|---:|---:|---:|
| 50M | 12 | 2 | 64 | 6,144 | 192.0 MiB | 768.0 MiB |
| 150M | 9 | 4 | 64 | 9,216 | 288.0 MiB | 1,152.0 MiB |
| 1.5B | 24 | 4 | 128 | 49,152 | 1.5 GiB | 6.0 GiB |

These are memory-accounting reference points, not trained quality results. The
`1.5B` row is the materialized full-KV baseline used for the target geometry.

## Tokenizer decision (50M and 1.5B targets)

**Decision: train a 65,536-token byte-level BPE tokenizer** on the planned
10B-token mixture (`REAL_MODEL_TOKENIZER`, `REAL_MODEL_VOCAB_SIZE` in
`data/tokenizer_plan.py`), rather than reuse an open tokenizer. Both the 50M
and 1.5B presets use this vocabulary. The 1.5B tied embedding is **134.2M
parameters / 256 MiB at fp16** (~8.6% of the 1.56B model); the 50M geometry has
a **33.6M-parameter / 64 MiB** tied embedding and totals **79,180,288
parameters** (50M-class backbone plus the real 64K embedding). A typical 128K
open vocabulary would roughly double the embedding tax. The `--vocab-size` /
`--tokenizer-path` workflow in `scripts/pretrain.py` and `colab_pretrain.ipynb`
uses 65,536 by default.

GQA is 6,144 B/token; the latent cache is 1,536 B/token of KV payload, plus
position and score bookkeeping.

With quantization (payload + scales + positions + scores):

| Cache | Bits | Bytes/token | At 2,048 budget | Vs GQA fp16 |
|---|---:|---:|---:|---:|
| GQA | 16 | 6,144 | 12.0 MiB | 1× |
| GQA | 4 | 1,632 | 3.2 MiB | 3.8× |
| Latent | 16 | 1,680 | 3.3 MiB | 3.7× |
| Latent | 4 | 552 | 1.1 MiB | 11.1× |
| Latent | 2 | 360 | 0.7 MiB | 17.1× |

GLA state: 192 KiB for the three linear layers.

The budget is a hard cap; the exact KV store moves off-GPU in the paging phase.

Model sizes (64K byte-level BPE, tied embeddings): base preset **79,180,288**
parameters; hybrid preset **80,372,248** (the recurrent mixers are slightly
larger than the attention they replace). The MLA preset is **78,197,248**
parameters (about 1M fewer than base).

## Memory hierarchy tiers

- **Exact ledger** (`ledger.py`): verbatim spans + identifier index; `route_query`
  sends identifier hits straight to it.
- **Summary sketch** (`sketch.py`): hierarchical segment summaries with a dense
  vector index, `search`, `retrieve_spans`, and `memory_state` (pluggable
  embedder; default is a deterministic hashing baseline).
- **Event log** (`events.py`): append-only event store with periodic
  checkpoints and exact replay from the nearest checkpoint; wraps register
  machine traces via `EventLog.from_register_machine`.
- **Learned router** (`router.py`): `query_features`, `oracle_source`,
  `LinearSoftmaxRouter`, and `LearnedRouter` over `ledger / sketch / state /
  sparse_kv / fallback`, with an uncertainty threshold and fallback scan.
- **Training objectives** (`train/losses.py`): distillation KL, retrieval
  InfoNCE, routing cross-entropy, state consistency, and budget regularizer.

## What is still empirical

- The sketch default embedder is a lexical hashing baseline; a trained dense
  encoder can be supplied via the `embedder` argument.
- Learned-router quality and oracle-vs-learned routing gaps need trained-model
  evaluation runs.
- The 1.5B preset (`preset_1_5b`) and 150M proxy scaffold (`preset_150m`) are
  defined; full-scale pretraining numbers are measurement work, not missing
  code.
