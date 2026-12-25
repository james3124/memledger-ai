# Experiment log

Append-only. Each entry: date, command, result, interpretation.

## 2026-12-22

**Environment**: torch 2.16.0+cpu, Python 3.12, CPU only, no numpy (torch warning only).

**50M parameter count**

```
PYTHONPATH=src python3 scripts/train_smoke.py --steps 5 --batch-size 2 --seq-len 64
```

- parameters: 49,820,160
- config: 12 layers, d_model 512, 8 heads / 2 KV heads, head_dim 64, 8K vocab, tied embeddings
- loss: 9.1150 → 6.8379 over 5 steps
- speed: ~5.3 s/step on CPU

Interpretation: the backbone, loss, optimizer, and KV-cache path are wired correctly.
This is a plumbing check on random tokens, not a learning result.

**Test suite**

```
PYTHONPATH=src python3 -m unittest discover -s tests
```

- 33 tests, all passing
- covers memory accounting, both generators, byte tokenizer, NIAH dataset masking,
  50M parameter count, causality, and incremental cache vs full forward

**NIAH-ID training smoke** (short run, CPU)

```
PYTHONPATH=src python3 scripts/train_niah.py --steps 10 --batch-size 1 \
  --n-sentences 4 --n-needles 2 --max-len 512 --n-samples 8 \
  --eval-every 5 --eval-samples 2
```

- parameters: 45,756,928 (byte vocab 256 instead of 8192)
- loss: 5.3524 → 3.5427 over 10 steps
- exact-match: 0.000 at steps 5 and 10 (2 eval samples)
- speed: ~14 s/step on CPU

Interpretation: the end-to-end path (dataset → masked answer loss → greedy decode →
exact match) works. Ten steps is far too few to learn identifier→value recall; the
loss drop mostly reflects the answer format and digit distribution. Next run: 100
steps with a larger eval set to see whether exact match moves off zero.

**Packaging fix**: generators moved from `data/generators/` to
`src/memledger/data/generators/` so scripts and installed packages resolve the
same imports. Full suite re-run after the move: 33 tests, OK.

**Architecture v1** (bounded memory, first slice)

- `attention.py`: GQA + RoPE + key-validity mask + external-memory prefix +
  importance-pruned KV cache with a hard token budget (`cache_budget`) and a
  recency window (`cache_window`).
- `linear_attention.py`: exact chunked gated linear attention with a fixed-size
  recurrent state; enabled every `linear_attention_every` layers.
- `memory.py`: `MemoryState(tokens, mask, sources)`, consumed as a K/V prefix
  through the existing projections (zero extra parameters).
- `hybrid.py`: `Past(layers, length)` cache container; `preset_50m_hybrid()`
  enables 3 recurrent layers and a 2,048-token KV budget.

Full suite after the change: **47 tests, all passing**. Covers padding-key
masking, per-layer cache caps, memory masking and gradients, chunked-GLA vs a
naive reference, state carry across calls, and incremental-vs-full forward.

Confirmed sizes: base **49,820,160** parameters, hybrid **51,012,096**
parameters. KV at the 50M geometry is **6,144 B/token**: 24.0 MiB at 4K,
12.0 MiB at the 2,048-token budget.

Still missing from the architecture: latent KV / MLA, KV quantization, host
paging, learned router, and the ledger/sketch stores themselves.

**Latent KV (MLA-style)**

- `LatentAttention` + `LatentKVCache`: the cache holds a 64-dim KV latent and
  absolute positions; K/V are reconstructed on read and RoPE is applied from the
  stored positions.
- KV payload: **1,536 B/token** vs 6,144 B/token for GQA (4× smaller);
  3.0 MiB at the 2,048-token budget (3.3 MiB with bookkeeping).
- Full suite after the change: **53 tests, all passing** (adds latent cache
  shape, incremental-vs-full equivalence, budget capping, memory-prefix, and
  latent-vs-materialized size checks).

Still missing: KV quantization, host paging, cross-layer sharing, learned
router, and the ledger/sketch stores.

**KV cache quantization**

- `QuantizedTensor` in `models/quantization.py`: symmetric scales, bit-packed at
  2/4/8 bits, dequantized on read. Works with both the GQA and latent caches.
- Inference-only (`use_cache=True`); training keeps fp16 KV.
- Effective cache at the 50M geometry: latent 4-bit **552 B/token** vs 1,704
  B/token latent fp16 vs 6,144 B/token GQA fp16 (11.1×).
- Full suite: **62 tests, all passing** (adds round-trip error bounds, packing
  shapes, quantized incremental-vs-full equivalence, cache byte reduction, and
  budget + quantization together).

**Host paging**

- `HostKVStore` in `models/paging.py` plus spill-on-eviction in both attention
  variants. Evicted blocks are searchable and fetchable; LRU capacity and byte
  accounting included.
- `MemLedgerLM.retrieve_host(layer, query, top_k)` exposes retrieval.
- v1 limits: single-sequence batches, unquantized blocks, no prefetch.
- Paging tests: **9 passing** (put/get/LRU, search, fetch, byte accounting,
  token preservation across evictions, latent paging, retrieval API).

**Draft-verify decoding**

- `generate/speculative.py`: bounded-cache draft, exact-cache verify, accepted
  prefix + exact correction. Output is identical to exact greedy decoding.
- Multi-token verification now allowed for unpruned caches; `Past`, `LayerKVCache`
  and `LatentKVCache` gained `truncate`/`clone`.
- Speculative tests: **5 passing**. Note: the unbounded exact cache here is an
  oracle for measuring the upper bound, not the deployment design.

**Exact text ledger** (`ledger.py`)

- `TokenLedger` stores verbatim spans, int32 tokens, and separate raw and
  normalized identifier indexes.
- It stores **no KV cache**. At 4M tokens it is tens of MB; KV at 4M is GBs.
- Ledger tests: **8 passing** (normalization, case-sensitive lookup, duplicates,
  tokenizer, explicit tokens, missing ids, and a ledger-vs-KV size check).

**Ledger read path**

- `ledger_memory_state` converts exact spans into `MemoryState` slots: token
  embeddings plus a sinusoidal position signal, so slot order is not lost. No
  KV is stored; memory K/V is recomputed each forward.
- Memory-read tests: **6 passing** (position signal, span retrieval, empty
  lookup, slot cap, permutation symmetry, and model consumption).

**Full suite**: **108 tests, OK** (40.5 s), covering the architecture, memory
hierarchy, quantization, paging, OpMech, optimizers, data, and ledger.

**RoPE without a full table**

- Replaced the `(max_seq_len, head_dim)` cos/sin buffer with inverse
  frequencies and on-the-fly rotation.
- Why: at 4M tokens the table was ~2 GiB in fp32, breaking the 900 MB inference
  budget by itself.
- The MLA path derives key rotations from stored positions via `position_ids`.
- Full suite after the refactor: **120 tests, OK** (57.8 s).

**Checkpoint/resume**: the NIAH trainer now supports `--checkpoint-dir`,
`--checkpoint-every`, and `--resume` after two server-restart cancellations.
Validated: a 4-step run saved at step 4 and the next invocation resumed at
step 5 (no further steps because the total was reached). Added a guard that
rejects a checkpoint whose task/optimizer config differs. The 300-step AdamW
and RAdam runs were relaunched with `--resume --checkpoint-every 25`.

**NIAH diagnostic**: after 4 steps the greedy prediction was
`'kkkkkkkkkkkk'` for answer `'tok-5eae170f'` — the model collapses to a
repeated byte. Track whether longer runs escape this; if not, the next fix is
a curriculum with shorter values, not more steps.

**NIAH, 300 steps, RAdam** (1,024 training samples, eval set of 8)

- resumed at step 76 after a restart, then completed to step 300
- train loss: 0.0397 at step 90 → 0.0094 at step 300
- exact-match: **0.000** at steps 100, 200, 300
- predictions are degenerate repeats: `'222222222222'`, `'oooooooooooo'`,
  `'kkkkkkkkkkkk'`, `'777777777777'` for 12-character `tok-` answers

Interpretation: low teacher-forced loss with zero free-running exact match means
the model learned the answer format and local statistics, not identifier→value
binding or copying. It never emits the `tok-` prefix or the needle's digits.
This is the case the ledger/copy path is designed for: exact identifiers should
not depend on the LM learning to copy. For the neural path, the next experiment
is a curriculum with shorter values (2–4 hex digits) and fewer needles.

The AdamW run (same data, same seed) finished with the same outcome: loss
0.0024, exact-match 0.000, and a constant prediction `'dddddddddddd'` for every
eval sample. Optimizer choice is not the bottleneck.

**NIAH, 150 steps, 2-digit values** (AdamW)

- train loss: 5.4690 → 0.6693 (spiky; 0.0090 at step 135)
- exact-match: **0.000** at steps 50, 100, 150
- predictions: `'999999999999'`, `'777777777777'`, `'888888888888'`

Shorter answers did not help. The model still emits a constant byte run rather
than `tok-` plus the needle's digits, so the failure is retrieval/binding, not
answer length. Next: the minimal task (1 needle, 1 sentence) with raw generated
strings printed instead of the stripped ones.

**NIAH minimal task, 200 steps** (1 needle, 1 sentence, 2-digit value)

- train loss: 5.3074 → 0.0190 (spiky; 0.0152 at step 120)
- exact-match: **0.000** at steps 50, 100, 150, 200
- predictions: constant runs `'555555555555'`, `'866666666666'`,
  `'tttttttttttt'`, `'333333333333'`

Even with no distractor and one needle, free-running generation fails while
teacher-forced loss gets low. This rules out "too many distractors" as the cause.
The decisive next test is overfitting a single example, which separates
capacity/optimization from generalization (or exposes an eval bug).

**NIAH dataset alignment bug** (found by the diagnostic)

- The targets were `[-100] * P + completion`, so at the first completion
  position the target was the token already present in the input. The model was
  trained to reproduce the current token, and the first answer token was never
  supervised.
- This explains the copy attractor (`'333…'`), the low teacher-forced loss, and
  the zero exact match. **All earlier NIAH numbers are invalid as recall
  measurements.**
- Fix: `targets = [-100] * (P - 1) + completion + [-100]`, plus a test that
  `targets[i] == input_ids[i + 1]` at every supervised position.
- Data tests: **7 passing**. Corrected one-example overfit control relaunched.

**Corrected overfit control**: exact-match **1.000 from step 25 onward** (loss
5.6673 → 0.0017). The 50M model can represent the NIAH lookup and copy the
answer exactly; the earlier failures were the alignment bug, not capacity. The
real held-out NIAH run is now the meaningful measurement.

**Closure evaluation: 50M fast path + exact ledger** (64 held-out NIAH samples,
checkpoint step 200; the 8-sample run agreed)

- factors: `r=0.000  a=0.000  b=0.000  S=1  F=1  X=1  tau=1.000`
- **predicted VCR = 1.0000, empirical recall = 1.0000** (64/64)
- The LM answered `' tok-0000\n'` for every query, so all 64 were rejected and
  served by the ledger. This is the first end-to-end instance of the theorem:
  100% exact recall despite zero fast-path recall.
- The cost is latency: `tau = 1`, every query pays the fallback. Improving the
  LM is now a latency problem for class A, not a recall problem.
- Caveat: `W=1` by the denominator (each query's evidence was written to the
  ledger), and the fast path is a single 50M checkpoint.

**Route-first closure** (8 NIAH samples, same checkpoint)

- router: **8/8 to the ledger, 0 LM calls, 0.000 s in the LM**
- factors: `r=1.000  a=0.000  b=0.000  S=1  F=1  X=1  tau=0.000`
- predicted VCR = empirical recall = **1.0000**
- This is the latency-optimal class-A path: exact recall at hash-lookup cost,
  with the transformer bypassed entirely.

**Latency profile** (CPU, 100K ledger spans, 50M KV geometry; relative numbers)

```
ledger: 100,000 spans, 13,344,450 bytes
op                         median us
ledger.lookup                    6.5
ledger.answer_exact             15.8
router.route_query              28.8
kv.prune 2048->512            4580.1
kv.readout 2048              41879.9
host.search 100 blocks        8320.6
host.get                         1.4
host.fetch 8 blocks            691.7
```

The exact-ID path costs tens of microseconds; every KV operation costs
milliseconds. That is the quantitative case for route-first.

**Minimal induction task** (from the induction-heads lead, arXiv:2209.11895)

- `data/induction.py`: `[A][B] … [A] -> [B]` with single-letter tokens, no
  haystack and no `tok-` prefix.
- `train_niah.py --task induction` reuses checkpointing, warmup, clipping, and
  the prefix/token-accuracy evals.
- Generator tests: **4 passing**. A 200-step, batch-4 training run is in flight.

**Induction run, 200 steps** (length 16, vocab 4, byte tokenizer)

- exact-match: 0.000 (50) → 0.250 (100) → 0.375 (150) → **0.500 (200)**
- mean prefix: 0.67; answer-token accuracy: 0.833 at step 200
- first correct held-out completion: never seen in the NIAH runs
- The remaining errors are the answer letter, not the format
- Continued from the step-200 checkpoint to test whether it approaches 1.0

**Induction continuation to step 600** (32 held-out samples)

- resumed at step 426 after restarts; completed to step 600
- step 500: exact **0.469**, prefix 0.65, token-acc 0.823
- step 600: exact **0.219**, prefix 0.48, token-acc 0.740
- EMA loss stayed ~0.45–0.47; fixed validation loss 0.4562 → 0.5004
- Interpretation: it plateaued/regressed rather than approaching ceiling.
  The step-200 0.500 on 8 samples was not a reliable estimate.

**Layer probes, induction checkpoint step 600** (standardized activations)

- embedding test accuracy: 0.281
- layer 1: **0.469** (best generalization)
- layers 2–12: 0.281–0.328 despite train accuracy rising to ~0.98
- Interpretation: the linear probes heavily overfit 128 training samples in
  512 dimensions after the early layers. There is weak generalizable answer
  signal at layer 1, but no reliable late-layer linear readout.

**Induction auxiliary run invalidated by full-loss target bug**

- Loss fell to ~0.0001 by step 60, but every held-out prediction was
  `'>>>>>>>>>>>>'` and exact match stayed 0.000.
- Cause: `--loss-mode full` used unshifted `input_ids` as targets, training
  identity copying instead of next-token prediction.
- Fix: full targets are now shifted by one position and padding-masked;
  regression test added. Training-logging tests: **6 passing**.
- The queued loop run was stopped before training. The old auxiliary
  checkpoint is poisoned and must not be resumed.

**Corrected induction + auxiliary test, 100 steps**

- Full-sequence loss (shifted), linear schedule, aux weight 0.5 on layers 1–2
- Loss: 5.5915 → 0.6263; validation 4.4626 → 0.6395; aux 5.5925 → 0.6487
- Exact match: 0.000 at steps 25/50, 0.281 at 75, **0.344 at 100** (32 samples)
- Token accuracy: 0.781 at step 100
- This is the first corrected full-loss run; the earlier near-zero losses were
  the identity-target bug above.
- Statistical caution: 11/32 exact matches versus 8 expected by four-letter
  chance is not reliable evidence of induction learning. Token accuracy is
  inflated by the easy space/newline tokens.

**Looped induction comparison, 100 steps**

- Same data/schedule as the corrected auxiliary run, but two passes over
  layers 6–11 with damp gates and no auxiliary loss
- Exact match: 0.000 (25), 0.219 (50), 0.219 (75), **0.469 (100)**
- Validation loss: 0.6295; token accuracy: 0.823
- Better than the auxiliary run's 0.344 at step 100, but still far from mastery

**Block-sparse attention + cross-layer index reuse** (from the GLM-5 loop diagram)

- `models/sparse_attention.py`: mean-pooled Q/K block scores, causal top-k selection
  plus always-local blocks, gathered-block SDPA with an in-block causal mask.
- `IndexState` lets one layer run the indexer and later layers reuse its indices
  (`index_every`), matching the diagram's "w/ indexer" / "reuse top-k indices".
- Integrated into GQA prefill; decode keeps using the bounded cache. Memory
  prefix still falls back to dense attention, so the two banks are not yet
  unified with the ledger path.
- The memory prefix is now part of the sparse branch: prefix K/V plus the
  selected text blocks share one softmax (`prefix_k/v/mask`), so the exact
  memory bank and the local/sparse bank are unified.
- Sparse-attention tests: **11 passing** (dense equivalence when all blocks are
  selected, causality, causal/local selection, shared-index reuse, model
  forward with reuse, prefix-vs-manual-dense, prefix validation).
- ZHA-aligned upgrade: configurable branching, optional reference-query tangent
  summaries (attention-weighted keys plus log-sum-exp biases), adaptive top-p
  expansion, and learnable reference-query parameters. Sparse tests after the
  upgrade: **16 passing** with warnings as errors. Reference queries are not
  KL-trained yet; selection remains discrete/detached.
- Stage-wise looping (from Looped ConvNeXt): multiple `(start, end, passes)`
  segments, runtime pass override, per-application caches, and per-pass exit
  supervision in the trainer. Targeted looping/training tests: **13 passing**.

**Corrected held-out NIAH, 200 steps** (1,024 samples, 4 sentences, 2 needles)

- exact-match: **0.000** at steps 50, 100, 150, 200
- loss: ~1.2 at the end
- predictions are now well-formed and terminate: `' tok-\n'`, `' tok-8\n'`,
  `' tok-eeee\n'`, `' tok-0000\n'`

Interpretation: the format and the stop token are learned, but the value is not
bound to the identifier (the same wrong value is emitted for different
questions). Since the single-example control reaches 1.000, this is a
generalization problem, not capacity. Next: the minimal corrected task and a
full-sequence-loss variant.

**Minimal corrected NIAH, 200 steps** (1 needle, 1 sentence, 2-digit value)

- resumed at step 51, completed to 200
- exact-match: **0.000** at steps 100, 150, 200
- loss: 0.60–0.99
- predictions are well-formed but constant per eval: `' tok-a\n'`,
  `' tok-bb\n'`, `' tok-0f\n'`

Even the easiest lookup does not generalize after 200 steps on 1,024 samples.
It is not capacity (the overfit control is 1.000) and not format (the output
shape is right). The remaining hypothesis is undertraining: a 1,000-step,
4,096-sample run is launched next.

**Minimal NIAH, word tokenizer, 200 steps** (vocab 203)

- exact-match: **0.000** at steps 50, 100, 150, 200
- loss: ~0.92–1.66
- predictions are structured now: `' tok-\ntok-\ntok-\ntok-'`, `' tok-5\n\n…'`,
  `' tok-9\n…'`, `' tok-66\n\n\n6666'`

Tokenization changes the failure mode (the format and some digits appear) but
not the binding: the same value is emitted for different questions. It is not
the main bottleneck.

**Adaptive learning-rate optimizer**

- `RAdam` in `train/optim.py` (arXiv:1908.03265), selectable in the NIAH trainer
  with `--optimizer radam`.
- Optimizer tests: **4 passing** (quadratic convergence, state tracking,
  sparse-gradient guard, argument validation).
- The RAdam-vs-AdamW NIAH comparison waits for the 300-step baseline.

**OpMech core** (arXiv:2605.09968)

- `models/opmech.py`: order-gap `Ω(θ;e) = d(Q(P_e(θ)), P_e(Q(θ)))`, the
  decision-level `Ω^π`, the windowed stopping rule (eq. 24), the accumulated-gap
  consolidation scheduler (eq. 25), and a KV-cache instantiation where
  `P_e` = append, `Q` = budget pruning, and `π` = attention readout.
- OpMech tests: **14 passing** (generic order-gap, decision-level gap, stopper,
  scheduler, KV expand/prune, and the budget-difference case).
- Full suite after paging + RAdam: **75 tests, OK** (54.2 s).

**NIAH-ID, 100 steps** (50M, byte vocab)

```
PYTHONPATH=src python3 scripts/train_niah.py --steps 100 --batch-size 1 \
  --n-sentences 4 --n-needles 2 --max-len 512 --n-samples 64 \
  --eval-every 25 --eval-samples 4
```

- parameters: 45,756,928
- train loss: 5.5178 → 0.0059
- exact-match: **0.000** at steps 25, 50, 75, 100 (held-out eval set)

Interpretation: the model memorized the 64 training samples rather than learning
identifier→value lookup. The next run must use a much larger training set
(≥4K samples), inspect generated answers instead of only exact match, and
probably a curriculum (fewer needles / shorter haystacks first).

**Code-review fixes**

- Register-machine renders now include the initial state.
- Evaluation generation length adapts to the full answer.
- Checkpoints are saved atomically with the model config; resume guards cover
  more options, and diagnose/eval/probe scripts rebuild saved architectures.
- Looped models now support per-application incremental KV/GLA/latent caches.
- Speculative decoding validates compatibility and stops at EOS inside a block.
- Host paging moves blocks to CPU and validates shapes/configurations.
- DAMI initialization is idempotent; calibration excludes padding.
- Removed the stale top-level `data/` duplicate and added `.gitignore`.
- Full suite after fixes: **196 tests, OK** (45.7 s; one sparse-tensor warning
  from the RAdam test fixture).

## 2026-12-25

**M0 reference numbers and tokenizer decision**

- `eval/efficiency.py`: `ModelSpec.from_config`, `FullKVReference`, and
  `full_kv_reference` compute reproducible materialized fp16 GQA baselines at
  32K/128K. Values: 50M `6,144 B/token` → `192 MiB / 768 MiB`; 150M
  `9,216 B/token` → `288 MiB / 1,152 MiB`; 1.5B `49,152 B/token` →
  `1.5 GiB / 6.0 GiB`.
- `data/tokenizer_plan.py`: locked the real 1.5B tokenizer to **65,536-token
  byte-level BPE** (`train-64k-byte-level-bpe`) on a 10B-token sample. Tied
  embedding cost is `134.2M` params / `256 MiB` fp16 (`~8.6%` of the 1.56B
  target); a 128K open vocab would double that to `512 MiB`.
- Reproduce both with `PYTHONPATH=src python3 scripts/reference_numbers.py`.
- Added `tests/test_tokenizer_plan.py` and extended `tests/test_efficiency.py`;
  full suite: **246 tests, OK** (65.1 s).

**50M preset uses the shared 64K byte-level BPE vocabulary**

- `preset_50m` now uses `vocab_size=65536`; transformer geometry is unchanged
  (`d_model=512`, 12 layers, 8/2 heads, head_dim 64, 6,144 B/token KV).
- Honest total parameter counts with tied embeddings: base **79,180,288**,
  hybrid **80,372,248**, MLA **78,197,248** (about 33.6M params / 64 MiB of the
  base count is the 64K embedding). This is the accepted ~78–79M total rather
  than calling the old 49.8M 8K-vocab model a 64K-tokenizer model.
- `scripts/pretrain.py` default `--vocab-size` and
  `colab_pretrain.ipynb` `VOCAB_SIZE` are now 65,536. Both Colab notebooks
  print the 50M 64K embedding cost, preset parameter count, and 50M full-KV
  reference sizes at 32K/128K; stale 16K/byte-vocab export notes were updated
  (64K 50M trainer checkpoint ~0.95 GB with fp32 optimizer state).
- Full suite re-run: **246 tests, OK** (99.1 s).
