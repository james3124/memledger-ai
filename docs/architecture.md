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
- Blocks are sequence-first tensors; the first tensor is the search key.
- `HostKVStore` supports similarity search, fetch, LRU capacity, and byte
  accounting; `MemLedgerLM.retrieve_host(layer, query, top_k)` retrieves blocks
  for verification or fallback.
- v1 pages single-sequence batches and unquantized tensors. It has no prefetch
  policy yet.

### 5. Consolidation-expansion control (`models/opmech.py`)

Implements the core of arXiv:2605.09968:

- **Order-gap**: `Ω(θ;e) = d(Q(P_e(θ)), P_e(Q(θ)))`, plus the decision-level
  variant `Ω^π`.
- **Stopper** (eq. 24): settle when the windowed mean gap stays below ε.
- **Scheduler** (eq. 25): consolidate when the accumulated gap exceeds a cost.
- **KV adapter**: `P_e` = append, `Q` = budget prune, `π` = attention readout.

The gap is not yet driving the forward path; that is the next integration step.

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
| 1M | 6.0 GiB | 1.5 GiB |
| 4M | 24.0 GiB | 6.0 GiB |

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

Model sizes: base preset **49,820,160** parameters; hybrid preset
**51,012,096** (the recurrent mixers are slightly larger than the attention
they replace). The MLA preset is 50M-class with roughly 1M fewer parameters.

## What v1 does not include yet

- Prefetch policy and multi-sequence paging.
- Cross-layer KV sharing.
- A learned router over memory sources.
- The summary sketch (the ledger is implemented; the sketch is still
  Python-side).
