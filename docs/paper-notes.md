# Paper notes: what we adopt

Reading notes for four December 2026 papers closest to MemLedger. Sources: full
abstracts plus extracted method/results sections from the arXiv HTML. These are
notes, not reimplementations.

## RAPID (2612.32443) — KV compression

**Mechanism.** Layer-wise latent KV, cross-layer budget allocation, per-token
prefix lengths, per-dimension quantization with Lloyd–Max codebooks, exact rows,
and a value refit. The allocation is driven by a second-order model of the
attention-output error around the uncompressed cache: a curvature matrix `G`
gives a latent basis and per-latent sensitivities, which become a byte price for
each cached row.

**Results.** 20× compression with at most 1–2.3 points of quality loss on
LongHealth/RULER across Qwen3-4B, Llama-3.1-8B, GLM-4.7-Flash (already MLA), and
GPT-OSS-120B. 50× is also evaluated. No training data; only context queries and
attention projections are needed.

**Ablations that matter.** Removing the value refit raises error 31–76%;
replacing the curvature basis with plain SVD raises it 1.5–2.7×; averaging
sensitivities over tokens raises it 1.9–5.2×; equal per-layer budgets raise it
15–25%.

**What we adopt.**
1. A **sensitivity-based allocator** for our cache budget instead of a uniform
   per-layer budget.
2. **Per-token prefix lengths** rather than one sparse budget for every token.
3. **Value refit / exact rows** for high-sensitivity entries; these are cheap
   and the ablations say they matter most.
4. RAPID as the **compression baseline** we must beat at equal quality.

**Where we differ.** RAPID is a compression algorithm on a fixed cache. It
explicitly lists online/streaming compaction as future work. Our paged exact
store plus router is aimed at exactly that regime. We should not claim to beat
RAPID on pure compression; we should claim a better memory *system* when the
exact store is allowed.

## LinTree (2612.34279) — hierarchical sketch + copy pointer

**Mechanism.** A plug-and-play adapter after layer 1 of a frozen backbone. A
query-guided hierarchical tree compresses the input into a fixed 256-token
prefix, plus a 64-token local tail and 256 local "egress" copy-pointer slots.
Phase-synchronized positional indexing preserves order. Only the adapter is
trained (~2.5 h on one 80GB GPU at 8K sequences).

**Results.** Extrapolates to 128K on Gemma-3-27B-IT, Mistral-7B, and Qwen3-14B.
At 128K with 10 distractors, the copy pointer and hybrid raw spans are the
difference between 50%/35% and 100%/100% NIAH. Effective trunk ratio falls from
45% at 1K to 0.4% at 128K (4×–512× prefix compression).

**Ablations that matter.** Disabling the copy pointer collapses exact-string
NIAH to **0.0%**. Removing the 256-token soft prefix cuts TTFT 2.6× with no
retrieval loss. Adding 256 raw uncompressed tokens gives the largest accuracy
gain under heavy distractor load.

**What we adopt.**
1. **A fixed-size sketch prefix** as the conceptual memory, with a separate
   exact egress path. This is our sketch + ledger, made concrete.
2. **Copy-pointer slots** as the verbatim recall mechanism. LinTree's 0.0%
   ablation is the strongest evidence in these papers that learned compression
   alone does not preserve exact strings.
3. **Hybrid raw spans**: keep some uncompressed tokens in the prefix when
   distractor load is high.
4. **Adapter-only training** as a cheap ablation before full pretraining.

**Where we differ.** LinTree is a single-pass compression adapter and is
explicitly weaker on exhaustive document synthesis and unguided multi-document
reasoning; its LongBench QA numbers trail the teacher. Our ledger is lossless and
addressable, and our router can decide when to consult it. That is the gap we
should target.

## GALA (2612.10105) — global latent sharing

One shared global latent base at the first full-attention visit, plus
FP8-quantization-conditioned stage residuals across visits, in a 26.4B looped
MoE. 8× KV reduction to 2.25 KiB/token with 99.1% of six-benchmark accuracy
after distillation. Adds 0.06% bottleneck parameters.

**What we adopt.** Cross-layer (and cross-visit) KV sharing. Our MLA is
per-layer; GALA is the evidence that a shared base plus small residuals is the
next multiplier.

## HALO (2612.33231) — hybrid attention/linear

Full attention + Gated DeltaNet layers adapted to block diffusion, with
decomposed bidirectional GDN and an associative draft memory. Fine-tuned from
Qwen3.5-9B.

**What we adopt.** The hybrid layer recipe and cache accounting; the diffusion
machinery does not transfer to our autoregressive model.

## Concrete changes to MemLedger, in priority order

1. **Sketch/pointer split**: a fixed-size sketch prefix (e.g., 256 tokens) plus
   exact ledger slots, with an ablation that disables the exact path. Prediction
   from LinTree: exact-ID recall collapses without it.
2. **Cross-layer KV sharing** in the latent cache (GALA).
3. **Sensitivity-based budget allocation** across layers and tokens (RAPID).
4. **Value refit / exact rows** for high-sensitivity cache entries (RAPID).
5. **RAPID-style baseline** in the compression comparison, reported with the
   same quality metric and the same context lengths.

## Error-free inference (follow-up)

No compression paper can promise zero error from compression alone. Papers that
deliver lossless *inference* do it by verifying against the exact cache:

| Paper | arXiv | What it does |
|---|---|---|
| VeriCache: Turning Lossy KV Cache into Lossless LLM Inference | 2605.17613 | Compressed KV drafts tokens; full KV verifies them. Identical outputs to full-KV decoding at up to 4× throughput. Keeps full KV out of GPU memory and overlaps swap with decoding. |
| Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading | 2612.22688 | Self-speculative decoding + hierarchical KV caching. Small KV subset on GPU for drafting, full KV loaded once per verification. 1.30–2.79× on H100 NVL, 2.16–3.44× on GH200 over vLLM. |
| What exact recall costs, and what it misses | 2612.13325 | Bounded memory cannot escape forgetting for random values (proved in Lean); exact recall recovers only a minority of far-context gain. Exactness requires access to the exact store, not a fixed-size state. |
| ZipFusion: Lossless Compression of LLM Weights and KV Cache | 2610.33719 | Bit-exact outputs with ~22% KV compression and ~25% weight compression; 3.3× batch size, 3.33× peak decode throughput on H100/GB200. The strongest "no quality loss" compression paper, but the ratio is modest. |
| KeepKV: Periodic Lossless KV Cache Compression | 2504.09936 | Merging-based cache compression with single-step losslessness and multi-step error bounds; good quality at 10% budget, but not a 100% recall guarantee. |

Note the difference in kind: "Lossless KV Cache Compression to 2%" (2410.15252)
means bit-exact cache reconstruction, not bit-exact model outputs; its
"lossless performance" is task-level near-loss.

**What this means for us.** Our paged exact store is the verifier and the
bounded/latent/quantized cache is the drafter. A draft-verify loop turns the
value-refit error ablation into a throughput question rather than a correctness
one: the compressed cache only has to propose tokens, and the exact cache
decides. This is the strongest "our model will not have errors" story available,
and it is exactly the architecture we already have.

## Exact recall (2612.13325)

- Far context helps mainly through a few keys per head, not exact repeats.
  Exact recall recovers 12% of the far-context gain on prose and 38% on code in
  Gemma-3-1B.
- A pointer to a position costs ~$\log_2 N$ bits for $N$ tokens, versus 32,768
  bits per token for Gemma-3-1B's far KV cache.
- Approximate index with a $\sqrt{T}$ budget recovers nearly all of the oracle's
  share in four models at the tested lengths.
- Fixed-state memories forget with critical exponent $1/2$ for uniformly random
  values; a logarithmic state reaches that bound for random bits.
- At 128K exact key-value retrieval, oracle and index kept much less of full
  attention's accuracy in two of three models. Routing is the open problem.

Implication: this is the strongest quantitative argument for the text ledger +
pointer index, and for keeping the event log as the state source of truth.

## Tokenization

- **Sphota-Kosh** (2612.36773): multilingual byte-level BPE for smaller LMs.
  Starts from Mistral-Nemo, prunes the vocabulary, adds Indic merges; 144K
  vocab with 1.5% worse fertility than a 256K baseline and exact round-trip.
  Relevant to the vocab-size vs embedding-cost tradeoff under our 900 MB budget.
- **TOFU** (2612.35311): byte-level tokenizer inspector. Shows which characters
  are stored whole vs spelled as UTF-8 fragments; coverage tracks language
  priorities more than vocabulary size, and Unicode block reordering gives small
  gains for small byte-level LMs. Relevant to our byte-vs-word ablation.

## SubQ Savant / Subquadratic Sparse Attention

No arXiv paper for Savant itself was found; the SSA selection mechanism is
proprietary and undisclosed. Public sources are Subquadratic's Savant launch
post, its SSA explainer, and the SubQ-1.1-Small technical report (PDF, not
arXiv).

Reported approach:

- **SSA**: content-dependent selection of positions, then exact attention over
  the selected subset. Selection and attention are claimed linear in sequence
  length, unlike fixed-pattern sparse attention or quadratic indexers.
- 575× fewer attention FLOPs than dense GQA at 4M during prefill (per layer).
- **Native training**: sparsity is trained from the start rather than imposed
  on a dense model afterward. For 1.1-Small they converted an open-weight
  backbone, staged context extension (262K → 512K → 1M → 2M) with YaRN, and
  ran long-context continued pretraining on books, documents, and code.
- **Verifiable synthetic post-training**: graph-based generators create
  multi-million-token documents with programmatically known answers requiring
  multi-hop tracing, aggregation, and counting—not single-fact retrieval.
- **Loop breaking**: token-level preference optimization targeted at the exact
  point where reasoning begins to cycle.
- **Competence-anchored calibration**: estimate competence by repeated
  sampling; RL/preference training penalizes wrong answers more than
  abstentions when evidence is insufficient.
- **Sandbox coding RL**: multi-step repository tasks rewarded by executing and
  evaluating the resulting changes.

Related arXiv work on scalable indexers and long-context training:

- Zyphra Hierarchical Attention (2610.42112): tree of compressed key summaries;
  sublinear routing plus sparse attention.
- Latent Sparse Attention (2610.42147): learned hierarchical key clustering;
  distilled and natively trained variants.
- Mixture of Sparse Attention (2505.00315): expert-choice content routing.
- From 128K to 4M (2504.06214): staged ultra-long continued pretraining recipe.
- QwenLong-L1.5 (2512.12967): verifiable long-context data synthesis, stabilized
  RL, and memory-augmented processing beyond 4M.

Relevance to MemLedger: content-dependent block selection is the right
direction, but our current selector is mean-pooled Q/K with cross-layer reuse.
The graph-based verifiable generators are directly analogous to EventBench and
should be our post-training data model, not short-context hope.

## What we deliberately do not adopt

- Block-diffusion training (HALO): incompatible with our autoregressive setup.
- Frozen-backbone-only adaptation (LinTree): we train from scratch; use it as an
  ablation, not a constraint.
- Pure lossless KV write-back (ZipBack): useful for serving, but it does not
  address what to keep resident.
