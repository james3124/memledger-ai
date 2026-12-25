# MemLedger: a verifiable, budgeted memory hierarchy for long-horizon agents

Status: draft v0.2 · 2026-12-22 · working name only

**Decisions locked:** train the hybrid from scratch · inference footprint under 900 MB (weights + working set + ledger) · headline is 68 MB GPU-resident at 4M with an exact text ledger and on-demand KV recomputation · deliverable is a research paper + benchmark suite.

## TL;DR

- We are not building a bigger KV cache. We are building a **memory hierarchy** whose GPU-resident working set is sublinear in context, with exact storage paged off-GPU.
- **Exactness by construction** for identifiers and state invariants (ledger + event log); **learned compression** for conceptual recall (summaries + dense retrieval + sparse KV).
- The 7–68 MB GPU figure is plausible only as a *working set*: sparse KV + recurrent state + hierarchical index + ledger. The exact tier stores text spans, not KV: KV for a retrieved span is recomputed on demand and discarded.
- "100% recall" is defensible only for closed, verifiable query classes with a fallback path. Conceptual paraphrase recall is a probabilistic target (90–98%), not a guarantee.
- First six weeks: evaluation harness, memory accounting, synthetic task generators, and compression baselines. No model training until those numbers are trustworthy.

---

## 1. The target, restated precisely

Reference points from the brief:

| Setting | Full KV (fp16) | Bytes / token | Target working set | Bytes / token |
|---|---:|---:|---:|---:|
| 4M ctx, 1.5B | 112 GB | ~28 KB | 7–68 MB | 1.75–17 B |
| 100M ctx, 27B | 3.17–5.96 TiB | ~34–64 KB | 7–68 MB | 0.07–0.7 B |

Compression implied: 16,384× (112 GB → 7 MB) to 48,828× (3.17 TiB → 68 MB).

Two consequences worth stating up front:

1. **No bit-width trick alone can hit this.** Even 1-bit full KV at 4M is ~7 GB. The target forces a structural split: a small resident set plus a large exact store plus a routing mechanism.
2. **Attention compute is the second wall.** At 100M tokens dense attention is infeasible even with zero memory cost. The design must be sparse/linear in compute as well, or prefill will dominate.

We should adopt the brief's numbers as *reference points*, and build a memory calculator that recomputes them from (layers, KV heads, head dim, dtype, batch, context) so every claim is reproducible.

---

## 2. What "100% recall" can and cannot mean

Split recall into three classes with different guarantees:

| Class | Example | Guarantee we can honestly make | Mechanism |
|---|---|---|---|
| A. Exact identifier | UUID, hash, path, API key, version string, number | **100% on the defined denominator**, if the evidence was written and the identifier is present in the query or resolvable by the ledger | Verbatim ledger + exact index + verification/fallback |
| B. Conceptual paraphrase | "the service that rotates keys" with zero keyword overlap | **High recall target (90–98%)**, no guarantee | Summary tree + dense retrieval + sparse attention |
| C. Non-commutative state | apply events e1..eN in order; final stack/register/permutation | **100% by construction** on the benchmark, because the event log is ground truth | Event log + checkpoint/replay; neural state is the fast path |

Three rules:

- **The denominator is part of the claim.** "100% recall" means every query whose evidence was actually written and is answerable. Adversarial deletion/eviction is a separate, reported number.
- **The fallback is part of the guarantee.** When router uncertainty is high, scan the exact store. Recall stays at 100%; latency degrades. We report both.
- **Information theory still applies.** Arbitrary 100M-token KV contains far more than 68 MB of information. Compression is only possible relative to a query distribution. We state the distribution and test off-distribution.

This gives us a claim ladder instead of a single overclaim:

| Level | Claim | Evidence needed |
|---|---|---|
| L1 | 10–64× KV reduction at <1% quality drop | RULER, LongBench, 128K–1M |
| L2 | 100–1,000× with hybrid memory at 1M–4M | custom exact/concept/state suites |
| L3 | 10,000×+ GPU working set with paged exact store | memory accounting + oracle-vs-learned routing |
| L4 | 100% exact-ID and state recall on closed suites | verifiable benchmark + fallback |

### 2.1 Research questions

- **RQ1 (storage vs routing)**: at 4M tokens, how much exact-ID recall is lost to storage versus routing? Oracle routing gives the storage ceiling; learned routing gives the real number.
- **RQ2 (necessary components)**: at a fixed 68 MB budget, which of latent KV, quantization, sparse selection, recurrent state, summary sketch, and exact ledger are necessary for exact / conceptual / state recall?
- **RQ3 (exactness by construction)**: does an event log plus replay close the non-commutative state gap that a fixed-size neural state cannot?
- **RQ4 (budget Pareto)**: what is the quality-vs-bytes frontier from 7 MB to 68 MB to 512 MB, and where does it break?

### 2.2 Paper contributions

1. **MemLedger**: a budgeted memory hierarchy that separates verifiable exact storage from learned compression, with a router and a fallback path.
2. **EventBench**: a generator suite for million-event non-commutative state invariants with exact ground truth.
3. **Evaluation protocol**: oracle-vs-learned routing, GPU/host/disk memory accounting, and denominators for every "100%" claim.
4. **Empirical Pareto**: 4M-context results at 1.5B across component ablations and quantization/sparsity budgets.

---

## 3. Where the compression comes from

Compression factors multiply, but each has a quality cost. We measure the Pareto frontier, not the product of marketing numbers.

| Factor | Typical range | Cost / caveat |
|---|---:|---|
| Latent KV (MLA-style) | 4–30× | needs architecture change or distillation |
| GQA/MQA + cross-layer KV sharing | 2–8× | needs architecture change |
| Quantization (4-bit → 2-bit) | 4–8× | 2-bit is where quality usually breaks |
| Sparse selection / eviction | 10–100× | task-dependent; routing is the bottleneck |
| Recurrent / linear state | replaces long-range KV | fixed capacity; interference |
| Retrieval + paging (exact store off-GPU) | working-set only | latency, index memory, host bandwidth |
| Summarization / distillation | 10–100× | lossy; conceptual only |

A plausible L3 stack: 8× latent KV × 4× quantization × 32× sparse selection × 4× cross-layer sharing = 16,384×, with the exact tier stored as text and KV recomputed for retrieved spans. That is the *only* kind of decomposition that reaches the brief's numbers. Each factor must be ablated.

---

## 4. System architecture

```
                         ┌──────────────────────────────┐
 query ──► router/planner │  budgeted allocator (bytes)  │
                         └───────┬──────────────────────┘
             ┌───────────────┬───┴───────────┬────────────────┬──────────────┐
             ▼               ▼               ▼                ▼              ▼
      Exact Ledger    Semantic Sketch   Event State     Sparse KV      Paged KV
   (verbatim spans,  (summary tree,   (recurrent +    (recent window,  (host/disk,
    entity table,     dense index)     event log +     heavy hitters,  block index,
    trie/hash index)                   checkpoints)    retrieved blocks) prefetch)
             └───────────────┴───────────────┴────────────────┴──────────────┘
                                     ▼
                          evidence pack (spans + state)
                                     ▼
                        base model ──► answer + citations
```

### 4.1 Exact Ledger

- Stores verbatim spans with `(doc_id, offset)`, an entity table, an inverted index, and a trie/hash index for identifiers.
- **Stores no KV cache.** The exact tier is text/tokens plus an index. KV for a retrieved span is recomputed transiently and discarded. At 4M tokens the ledger is tens of MB; the KV for the same context is GBs.
- Values are never rewritten by the model; normalized keys (case, whitespace, unicode) are kept alongside the raw string.
- Budget: ~1–2 MB at 4M for the index; tens of MB with the text; ~4–40 MB at 100M. Overflow to host/disk.
- Guarantee: lookup is lossless. The failure mode is *routing* (query does not mention the identifier), not storage.

### 4.2 Semantic Sketch

- Hierarchical summaries at 4K / 64K / 1M / 16M segments, plus embeddings for dense retrieval.
- Used for zero-keyword paraphrase queries and as a coarse router.
- Budget: 2–8 MB resident; the rest on host.
- Explicitly lossy; every answer must cite a span in the ledger when one exists.

### 4.3 Event State

- Fast path: gated delta-rule or Mamba-2 state in a subset of layers, low-rank, fp16.
- Exact path: append-only event log with periodic checkpoints; replay from the nearest checkpoint for exact state queries.
- This is how non-commutative invariants get a 100% guarantee: the neural state is an index, the log is the truth.
- Budget: 8–16 MB at 4M; 8–16 MB at 100M (fixed, if state is in 1/8 of layers and low-rank). A full state in every layer would already exceed 68 MB at 27B.

### 4.4 Sparse KV Cache

- Block size 64; per-block summary key; top-k block selection; recent window; heavy-hitter retention.
- 2–4 bit quantization with per-channel/per-token scales; K and V treated differently (V is more sensitive at low bits).
- Budget: ~32–48 MB at 4M; ~24–48 MB at 100M.
- The sparse set is the model's "fast attention"; the ledger and paged store are its "slow memory".

### 4.5 Router / Planner

- v0: rules + uncertainty heuristics (query contains an identifier → ledger; query is conceptual → sketch; state verb → event state; otherwise sparse KV).
- v1: small policy (linear/MLP over query features and retrieval scores) trained on synthetic routing labels and distillation.
- Always exposes an uncertainty signal that triggers exhaustive scan/fallback.
- Evaluation must report **oracle routing** and **learned routing** separately. The gap is the research problem.

### 4.6 Paging

- The bounded KV working set can spill evicted blocks to host RAM (mmap) or NVMe, indexed by block id, with pinned-memory staging and prefetch based on router scores.
- The exact tier is the text ledger, not a paged KV store. When the router retrieves a span, its KV is recomputed for the span plus a local window and then discarded.
- This is what keeps the model small: text at 4M is ~4–16 MB, while KV at 4M is GBs.

### 4.7 Memory budgets (illustrative, to be recomputed)

Assumptions: 1.5B ≈ 28 KB/token full KV; 2-bit ≈ 3.5 KB/token; block index quantized to 32 dims × 8 bit; state in 1/4 of layers.

**4M, 1.5B, 68 MB GPU**

| Component | MB |
|---|---:|
| Sparse KV, 12K tokens @ 2-bit | ~42 |
| Recurrent state, 1/4 layers, low-rank | ~11 |
| Hierarchical block index | ~8 |
| Ledger + sketch | ~5 |
| Router + scratch | ~2 |
| **Total** | **~68** |

**4M, 1.5B, 7 MB GPU**: ~1K sparse tokens @ 2-bit (3.5 MB) + state (2 MB) + index/ledger (1.5 MB). Only viable for narrow tasks; that is the honest reading of the low end.

**100M, 27B, 68 MB GPU**: sparse KV at 1–2 bit must stay under ~25 MB (≈6–12K tokens), index ~25 MB (hierarchical, quantized), state ~10 MB (1/8 layers), ledger/sketch ~8 MB. Tight, and requires aggressive cross-layer sharing. **We should plan to report 128 MB at 27B if 68 MB costs too much quality, and say so.**

---

## 5. Model and training plan (from scratch)

### 5.1 Model specification v0 (1.5B) — strawman, to be ablated

| Component | v0 choice | Why |
|---|---|---|
| Layers | 24 | 1.5B at d_model 2048 |
| d_model | 2048 | standard width for this size |
| Attention | 16 heads, 4 KV heads, head_dim 128 | GQA baseline |
| KV representation | MLA latent 256 + RoPE 64 | 2–4× over plain GQA before quantization |
| Cross-layer KV sharing | every 2 layers | another ~2× |
| Linear-attention layers | every 4th layer (6 total), gated delta rule, state rank 64 | long-range state and non-commutative fast path |
| MLP | SwiGLU, 4× | standard |
| Vocab | 64K BPE trained on our mixture | avoids a 150K embedding tax |
| Positions | RoPE in attention layers only | linear layers are position-agnostic |
| Params | ~1.5B, tied embeddings | target |

This table is a starting point for the ablation, not a commitment. The architecture is chosen by the proxy experiments in M1.

### 5.2 Pretraining phases

| Phase | Model | Tokens | Context | Purpose | Rough H100-hours |
|---|---|---:|---:|---|---:|
| P0 proxy | 150M | 10B | 2K | attention-variant bake-off | ~100 |
| P0 proxy | 400M | 20B | 4K | confirm ranking | ~300 |
| P1 base | 1.5B | 100B | 8K | base model | ~1,500 |
| P2 long | 1.5B | 20B | 32K→1M | long-context extension, sparse kernels | ~4,000 |
| P3 memory | 1.5B | 5B | 128K→4M | ledger/router/summary specialization | ~1,000 |
| Eval + repeats | | | | | ~2,000 |
| **Total** | | | | | **~9,000** |

Assumptions: 30% MFU on H100 bf16. Long-context training and evaluation dominate. With failed runs and ablations, plan 2–3× (20–30k GPU-hours). At 32 H100s that is 4–6 weeks of wall-clock compute; at 8, 4–6 months.

**Data**
- P0/P1: FineWeb-Edu/DCLM 60%, code 20%, math 10%, books/papers 10% · 100B unique tokens.
- P2: long documents (books, code repos, arXiv, logs) packed into 1M-token sequences; 30% synthetic long tasks from Section 6.
- P3: synthetic memory tasks + agent traces + long documents with planted facts.

**Tokenizer**: train a 64K BPE on a 10B-token sample. Reusing an open tokenizer is the fallback if M0 shows the timeline is tight.

### 5.3 Objectives

- Next-token prediction in every phase.
- Long-context extension via RoPE scaling / position interpolation; no architecture change.
- Memory specialization: retrieval contrastive loss, routing cross-entropy against oracle labels, state-consistency loss, budget regularizer, distillation KL from a full-KV teacher at 128K.

### 5.4 What from-scratch buys and costs

**Buys**: native latent KV, cross-layer sharing, hybrid linear layers, sparse-attention kernels, memory cross-attention, and a clean benchmark story.

**Costs**: data pipeline, tokenizer, pretraining compute, no pretrained knowledge. A weak base model would invalidate every long-context result.

**Mitigation**: proxy models first; standard short-context checks (ARC, HellaSwag, MMLU subset) at every phase; do not start long-context work until P1 clears a quality floor (e.g., within 3 points of SmolLM2-1.7B on the short suite).

### 5.5 Optional: JEPA as an auxiliary objective (not the backbone)

JEPA predicts target *embeddings* rather than tokens, using an EMA target encoder and stop-gradient to avoid collapse. That makes it a representation/state learner, not a text generator: generation still needs a decoder. Text is also the hardest modality for JEPA, because targets are discrete, low-entropy, and the two "views" are not obvious; the "JEPA paradox in language" line of work argues the squared-error latent objective is a poor match for text encoders. Recent LLM-JEPA results show gains on paired-view tasks, but an independent audit found the gain disappeared once the baseline used a proper pad token. VL-JEPA takes the multimodal version seriously: it predicts continuous embeddings of target text instead of tokens, which is a representation model, not an exact decoder. Treat JEPA as an experiment, not a foundation.

Where it could help MemLedger:

- **Sketch embeddings**: train the summary tree with a JEPA-style latent prediction loss instead of only contrastive loss.
- **Event-state fast path**: predict the next latent state from the current state and an event embedding; the event log remains the exact ground truth.
- **Router**: learn query/evidence representations with a predictive objective, then evaluate oracle-vs-learned routing.
- **Multimodal extension**: a JEPA encoder is a natural fit for video/audio/action (V-JEPA 2); the LLM would cross-attend into that latent space. This is out of scope for the text paper.

It does **not** replace the ledger or event log: latent prediction is lossy and cannot guarantee exact identifiers or non-commutative invariants.

Experiment gate: P3 ablation with λ ∈ {0.1, 0.5, 1}, paired views from (document, query), (event log, state), (code, description). Keep it only if it beats the tuned baseline by ≥2 points on held-out tasks with genuine paired views.

---

## 6. Synthetic task generators (the core IP)

All generators produce exact ground truth, controllable length/difficulty, and a "non-commutative" variant.

| Family | What it tests | Ground truth |
|---|---|---|
| NIAH-ID | exact identifiers, multi-needle, distractors | span match |
| Paraphrase recall | zero-keyword conceptual access | answer + judge |
| Register machine | ordered arithmetic/xor/swap events | final register |
| Stack / queue | push/pop, FIFO/LIFO interleavings | final structure |
| Permutation group | composition of permutations | final permutation |
| Graph mutations | edge insert/delete, reachability | final reachable set |
| Version control | commits with patches, reverts | file content at end |
| Event sourcing | bank transactions with reversals | balances |
| Tool-use traces | JSON patch, file edits, API calls | final workspace state |
| Multi-agent handoff | state passed through agents, out of order | final state |

Difficulty knobs: number of events (1K → 1M), number of entities, commutativity (swap adjacent ops), distractor density, conflicting updates, paraphrase strength.

---

## 7. Evaluation

### 7.1 Suites

- **Exact**: custom NIAH-ID, RULER NIAH/multi-key, HELMET.
- **Conceptual**: LongBench v2, ∞Bench, BABILong, custom paraphrase.
- **State**: EventBench (ours), BABILong, τ-bench, SWE-bench Verified traces.
- **Agentic**: long tool-use trajectories, custom state-mutation tasks.
- **Efficiency**: peak GPU MB, host GB, disk GB, bytes/token, TTFT, TPOT, prefill/decode tok/s at 128K/1M/4M/100M.

### 7.2 Primary metrics

- Exact-ID recall (string match), with denominator.
- Conceptual answer accuracy (exact + LLM judge, held-out judge calibration).
- State exactness (final-state equality), event-count stratified.
- Task success rate on agentic suites.
- Peak resident memory and throughput at each context length.
- **Oracle-router vs learned-router gap** and **fallback rate**.

### 7.3 Ablations

Remove one component at a time; vary sparse budget k ∈ {1K, 4K, 12K, 32K}; quantization {2, 3, 4} bit; state layers {0, 1/8, 1/4, all}; summary depth; router oracle vs learned; adversarial needle positions and update orders.

---

## 8. Milestones

| # | Weeks | Deliverable | Exit criteria | Pivot if failed |
|---|---|---|---|---|
| M0 | 1–2 | Harness, tokenizer decision, memory calculator, generators, claim-ladder doc | Reproducible full-KV numbers at 32K/128K; memory accounting in CI | Fix harness before any modeling |
| M1 | 3–8 | Proxy bake-off at 150M/400M: full KV vs MLA vs MLA+sharing vs hybrid+state vs sparse | One variant wins at matched params with ≥2× lower KV; Pareto curve | If no variant wins, simplify the architecture and re-scope |
| M2 | 9–14 | P1 1.5B base, 100B tokens, 8K | Short-context quality floor; stable training | Fix data/architecture before long context |
| M3 | 15–20 | P2 long-context 32K→1M | ≥16× KV reduction at <2% RULER drop; no loss spikes | If sparse kernels are unstable, fall back to a 128K target |
| M4 | 21–26 | P3 memory specialization + router at 1M | 4M: ≥99% exact-ID, ≥90% paraphrase, 100% EventBench, ≤68 MB GPU | If router < heuristic +5 pts, drop router training |
| M5 | 27–30 | Paging + full 4M eval + ablations | Reproducible 68 MB claim; oracle-vs-learned gap reported | Re-scope to 128 MB or narrower suites |
| M6 | 31–34 | Paper, code, benchmark release | Independent reproduction script | — |

Total: ~34 weeks for a small team with GPU access. The 100M/27B setting is a stretch goal; **4M at 1.5B is the primary scientific target**.

---

## 9. Engineering

### Repo layout

```
PLAN.md
README.md
configs/
src/memledger/
  memory/      ledger.py sketch.py state.py cache.py router.py allocator.py paging.py
  models/      hybrid.py adapters.py
  data/        tokenizer.py niah.py generators/
  train/       distill.py curriculum.py losses.py
  eval/        recall.py concept.py state_tasks.py agentic.py efficiency.py
  kernels/     (Triton: sparse attention, quantized KV, top-k)
benchmarks/
scripts/
tests/
docs/
```

### Stack

- PyTorch + Hugging Face for research; vLLM or SGLang for paged-attention serving experiments.
- FlashAttention-2/3 for the dense teacher; Triton for sparse/quantized kernels.
- W&B (or TensorBoard) logging; deterministic configs; one command per experiment.
- Host: ≥1–2 TiB RAM and fast NVMe for 100M tests; 8×A100/H100 for training.

### Compute (order of magnitude)

- 20–30k H100-hours for the from-scratch plan (P0–P3 plus failed runs and ablations), dominated by long-context training and evaluation.
- 8–32 GPUs for training; 1–2 TiB host RAM and NVMe for the 100M surrogate.
- 27B runs are out of scope for the paper; 1.5B at 4M is the target.

---

## 10. Risks and kill criteria

| Risk | Mitigation | Kill signal |
|---|---|---|
| Router misses exact evidence | multi-probe, uncertainty fallback, oracle-gap reporting | learned < 90% of oracle at 1M |
| 2-bit KV degrades quality | mixed precision (V higher), per-channel scales, QAT | >5% drop at 16× on RULER |
| Recurrent state interference | subset layers, gating, event log for exactness | no gain over event log alone |
| 100M eval cost/time | surrogate corpora, planted facts, batched sparse prefill | can't evaluate within budget |
| Host paging latency | prefetch, pinned memory, batch mode | decode < 5 tok/s at 100M |
| Overclaiming | claim ladder, denominators, oracle-vs-learned | headline not reproducible |
| Weak from-scratch base | proxy models, short-context quality floor before long-context work | P1 misses the floor by >3 points |

---

## 11. Claim discipline

Every reported number must include: context length, model, benchmark, denominator, memory accounting (GPU / host / disk separately), routing mode (oracle or learned), and fallback rate. No "100%" statement without a closed-set definition and a reproduction script. The 7–68 MB figure is always labeled *GPU-resident working set*, never total memory.

---

## 12. Decisions

**Resolved (2026-12-22)**

1. **Base model**: train from scratch. Architecture is chosen by proxy experiments (M1).
2. **Target**: research paper + benchmark suite.
3. **Headline**: 68 MB GPU-resident working set at 4M, with exact KV paged to host. 7 MB remains a secondary, narrow-workload result.

**Still open before M0**

4. **Compute and host hardware**: how many GPUs, how much RAM/NVMe?
5. **Tokenizer**: train 64K BPE (default) or reuse an open tokenizer to save time?
6. **Team and timeline**: how many people, and is 34 weeks realistic?

---

## 13. References (starting set)

**KV compression / eviction**: H2O, SnapKV, PyramidKV, Ada-KV, StreamingLLM, Quest, InfLLM, KIVI, QAQ, PolarQuant, TurboQuant.

**Sparse / efficient attention**: FlashAttention, NSA, MoBA, DeepSeek Sparse Attention, BigBird, Landmark Attention.

**Latent / shared KV**: Multi-head Latent Attention (DeepSeek-V2), YOCO, CLA, MLKV.

**Recurrent / hybrid**: Mamba-2, DeltaNet, Gated DeltaNet, RWKV-7, GLA, Infini-attention, Compressive Transformer, Memorizing Transformers, Jamba, Zamba, MiniMax-01, Qwen3-Next, Falcon-H1.

**Retrieval / agent memory**: RETRO, Atlas, kNN-LM, MemGPT/Letta, Mem0, A-MEM, Zep/Graphiti.

**JEPA / latent prediction**: I-JEPA, V-JEPA 2, LLM-JEPA (arXiv 2509.14252), JEPA-Reasoner (2512.19171), The JEPA Paradox in Language (2607.23531), VL-JEPA (2512.10942), U-JEPA (2611.41048), DLLM-JEPA (2606.00091), LeJEPA / SIGReg.

**Adaptive learning / consolidation**: RAdam (arXiv 1908.03265), Consolidation-Expansion Operator Mechanics (2605.09968), Data Attribution in Adaptive Learning (2604.04892).

**Benchmarks**: RULER, BABILong, ∞Bench, LongBench v2, L-Eval, ZeroSCROLLS, HELMET, τ-bench, SWE-bench.

---

## 14. First two weeks (concrete)

- [ ] `docs/claims.md`: claim ladder + definitions + denominators.
- [ ] `eval/efficiency.py`: memory calculator and peak-memory harness.
- [ ] `data/generators/`: NIAH-ID, paraphrase, register machine, stack, permutation.
- [ ] Full-KV reference numbers on an open 1.7B model at 32K/128K: RULER, custom suites.
- [ ] Reproduce SnapKV + KIVI at 128K; record the Pareto point.
- [ ] Tokenizer decision: train 64K BPE vs reuse; measure embedding cost either way.
- [ ] Data pipeline smoke test: 10B tokens sampled, deduplicated, packed.
- [ ] Proxy model scaffold (150M) with switchable attention: full KV / MLA / hybrid.
- [ ] Lock compute and team assumptions (Section 12).
