# Verifiable Memory: 100% Exact Recall Without a Full KV Cache

*Draft v0.1 · working title · results marked `TBD` are not yet measured*

## Abstract

Long-horizon agents need to recall exact identifiers, facts, and the effects of
long event sequences. The standard mechanism, a growing key-value (KV) cache,
costs gigabytes at million-token contexts, and compressing it is lossy: even
strong KV compressors trade accuracy for bytes, and bounded memory provably
cannot escape forgetting for arbitrary content. We separate what must be exact
from what may be approximate. MemLedger keeps an **exact verbatim text ledger**
(spans plus identifier indexes, no KV) as its non-lossy tier, a **bounded KV
working set** (low-rank latent, quantized, importance-pruned) as its fast tier,
and **recomputes KV transiently** for retrieved spans. We define recall by class
and denominator, introduce a benchmark suite spanning exact identifiers,
zero-keyword paraphrase, and million-event non-commutative state invariants,
and report oracle-versus-learned routing separately. On closed suites we target
**100% exact-identifier and state recall** at a **`TBD` MB GPU working set for
4M tokens**, while making no such claim for open-ended conceptual recall. We
state the impossibility boundary explicitly: no bounded memory guarantees
arbitrary exact recall, and our guarantee is relative to a defined store and
query class.

## 1. Introduction

- KV caches dominate long-context memory. Reference points: 112 GB at 4M on a
  1.5B model; 3.17–5.96 TiB at 100M on a 27B model.
- Compression helps but is lossy. Lossless compression is real but modest
  (~22% KV on datacenter GPUs, ZipFusion). Verified lossless inference keeps the
  full KV elsewhere (VeriCache, Coda).
- The information-theoretic boundary: bounded memory cannot escape forgetting
  for uniformly random values (What exact recall costs, 2612.13325).
- Our move: do not store KV exactly. Store **text** exactly. Text at 4M is
  tens of MB; KV is gigabytes. Recompute KV for the retrieved span.

**Contributions (planned).**

1. **MemLedger**: a memory hierarchy with an exact text ledger, a bounded
   latent/quantized KV working set, and transient recomputation.
2. **Recall taxonomy and claim protocol**: exact identifiers, conceptual
   paraphrase, non-commutative state; denominators; oracle-vs-learned routing;
   GPU/host/disk accounting.
3. **EventBench**: exact-ground-truth generators for ordered register machines,
   stacks, permutations, graph mutations, version control, and tool use.
4. **An empirical study at 4M** on a 1.5B hybrid model. `TBD`.

## 2. Related work

- **KV compression**: H2O, SnapKV, PyramidKV, Quest, KIVI, QAQ, PolarQuant,
  TurboQuant, RAPID (2612.32443).
- **Latent / shared KV**: MLA (DeepSeek-V2), YOCO, CLA, MLKV, GALA (2612.10105).
- **Lossless / verified inference**: ZipFusion (2610.33719), VeriCache
  (2605.17613), Coda (2612.22688), KeepKV (2504.09936).
- **Hybrid state models**: Mamba-2, DeltaNet, Gated DeltaNet, RWKV-7, GLA,
  Jamba, Zamba, HALO (2612.33231).
- **Sketch / pointer memory**: LinTree (2612.34279).
- **Agent memory**: MemGPT/Letta, Mem0, A-MEM, Zep/Graphiti.
- **Benchmarks**: RULER, BABILong, ∞Bench, LongBench v2, HELMET, SWE-bench,
  τ-bench.

## 3. Method

### 3.1 Memory tiers

| Tier | Stores | Size at 4M (50M model) | Exact? |
|---|---|---:|---|
| Ledger | verbatim spans, tokens, identifier indexes | tens of MB | yes |
| Working KV | latent KV, 2–4 bit, pruned to budget | ~1–3 MB at 2K budget | no |
| Recurrent state | GLA state in a subset of layers | ~192 KiB | approximate |
| Recomputed KV | transient for a retrieved span | discarded | as needed |

### 3.2 Architecture

- 1.5B hybrid: 24 layers, d_model 2048, GQA, MLA-style latent KV, cross-layer
  sharing, gated linear attention every 4th layer.
- Memory prefix: retrieved ledger slots enter attention as extra K/V and are
  never written to the text cache.
- Ledger slots carry token embeddings plus sinusoidal positions.

### 3.3 Read and write paths

- Write: tokens → spans → identifier index → summary sketch → bounded KV →
  evict (optionally page to host).
- Read: router → ledger / sketch / state / sparse KV / paged fallback →
  evidence pack → answer + citations.

### 3.4 What is guaranteed, and what is not

- **Exact identifiers**: 100% on the denominator of queries whose identifier is
  in the ledger and retrievable by the router. Fallback scan is allowed.
- **State invariants**: 100% on the benchmark by construction, because the
  event log is replayed exactly; the neural state is only a fast path.
- **Conceptual paraphrase**: a measured accuracy target, no guarantee.
- **No general 100% claim**: bounded memory cannot guarantee arbitrary recall.

## 4. Benchmarks

### 4.1 NIAH-ID

Planted identifier/value pairs in a haystack; the question names an identifier;
the answer is the exact value. Metrics: exact string match, with a denominator.
Variants: multi-needle, distractor identifiers, depth sweep, shuffled order.

### 4.2 EventBench

Million-event non-commutative state: register machine, stack/queue,
permutation group, graph mutations, version control, event sourcing, tool-use
traces, multi-agent handoff. Ground truth by deterministic replay. Metrics:
final-state equality, stratified by event count.

### 4.3 Zero-keyword paraphrase

A fact is stated, then queried with no shared content words. Metrics: answer
accuracy with a calibrated judge, plus human spot checks.

### 4.4 Memory and throughput

Peak GPU bytes, host bytes, disk bytes, bytes/token, TTFT, TPOT, prefill and
decode tokens/s at 128K / 1M / 4M.

## 5. Experimental protocol

- **Models**: 50M proxy for ablations; 1.5B hybrid for the headline. `TBD`
- **Baselines**: full KV; RAPID-style compression; sparse+quantized KV;
  bounded cache without ledger; ledger without the sketch; oracle routing.
- **Primary metrics**: exact-ID recall, EventBench exactness, paraphrase
  accuracy, GPU working-set bytes.
- **Ablations**: latent dimension, bits, cache budget, linear-layer ratio,
  ledger slot cap, memory positions, router learned vs oracle.
- **Claim protocol**: every number reports context, model, benchmark,
  denominator, routing mode, fallback rate, and GPU/host/disk memory.

## 6. Results

**Preliminary** (50M checkpoint, 64 NIAH-ID samples, byte tokenizer): the
Verbatim-Closure formula predicts recall 1.0000 and the measured recall is
1.0000 (64/64). The LM fast path had recall `r = 0.000` (it emitted the same
wrong value for every query), the verifier had false-accept `a = 0.000`, and the
fallback rate was `tau = 1.000`. This is the intended demonstration: exact-ID
recall is independent of fast-path quality; only latency depends on it.

`TBD` after the 1.5B runs. Tables to fill:

| Setting | Exact-ID | Paraphrase | EventBench | GPU MB |
|---|---:|---:|---:|---:|
| Full KV | | | | |
| RAPID-style | | | | |
| Ours, oracle routing | | | | |
| Ours, learned routing | | | | |

## 7. Limitations

- The 100% claims are relative to closed suites, a defined denominator, and a
  stored exact ledger. They are not universal recall guarantees.
- The router can miss evidence; we report the oracle gap and the fallback rate.
- Single scale (1.5B) and a text-only setting in this paper.
- Long-context evaluation is expensive; some results will be at 1M with
  extrapolation to 4M, clearly labeled if so.

## 8. Conclusion

Exactness is a property of where information is stored, not of how cleverly a
cache is compressed. A small model can have 100% exact recall on defined classes
if the exact information lives in a cheap store and KV is recomputed on demand.

## Appendix A. Claim ladder

L1: 10–64× KV reduction at <1% quality drop.
L2: 100–1,000× with hybrid memory at 1M–4M.
L3: 10,000×+ GPU working set with the exact text ledger.
L4: 100% exact-ID and state recall on closed suites.

## Appendix B. Reproduction

Repo layout and commands: see `README.md`, `PLAN.md`, and `docs/claims.md`.
