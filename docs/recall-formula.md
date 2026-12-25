# Verbatim-Closure Recall: a formula for 100% memory recall

Status: new result for MemLedger, 2026-12-23. Calculator:
`src/memledger/eval/recall_formula.py` (`ClosureRecall`). This refines the
recall classes in `docs/claims.md` and `PLAN.md` §2 into one equation.

## 1. The problem with the usual formula

A learned-only memory (compressed KV, summary, recurrent state) has recall

```
R_learned = r_write · r_store · r_route · r_extract ,   each factor < 1
```

so recall is strictly below 1, degrades as context grows, and improving it
means improving every factor at once — most of which fight the memory budget.

## 2. The Verbatim-Closure Recall (VCR) formula

Split the system into a **fast path** (router + sparse KV / sketch / neural
state, anything lossy) and a **verified fallback** (exhaustive scan of a
lossless verbatim ledger, or replay of an append-only event log). A
**verifier** accepts the fast answer only if it checks out; otherwise the
fallback runs and its answer is returned.

Per query, conditional on each stage (all in [0,1]):

| Symbol | Meaning |
|---|---|
| `W` | P(evidence was written to the exact store) |
| `S` | P(evidence survives until query time: no eviction/corruption) |
| `r` | P(fast path returns the correct evidence) |
| `a` | P(verifier accepts \| fast answer is wrong) — false-accept rate |
| `b` | P(verifier rejects \| fast answer is correct) — false-reject rate |
| `F` | P(exhaustive scan/replay finds it \| triggered) |
| `X` | P(answer correct \| evidence found) |

Composing the five terminal paths (fast-right/accepted, fast-right/rejected→
scan, fast-wrong/accepted, fast-wrong/rejected→scan, scan-miss) gives,
exactly — no independence assumption:

```
tau  =  r·b + (1−r)·(1−a)                       # fallback rate
R    =  W · S · X · ( 1 − (1−r)·a − (1−F)·tau )  # VCR formula
E[T] =  T_fast + tau · T_scan                   # expected latency
```

## 3. Theorem (100% closed-class recall)

**If** `W = S = X = F = 1` and the verifier is sound (`a = 0`), **then**
`R = 1` **for every fast-path recall `r ∈ [0,1]`**, including `r = 0`.

*Proof.* With `F = 1` every rejected query is recovered by the scan, so the
only loss path left is a wrong fast answer being accepted, probability
`(1−r)·a = 0`. ∎

Interpretation: with a decidable verifier and a lossless store, **router
quality does not disappear — it moves from the recall numerator to the
latency term**. `tau = 1 − r`: a weak router costs fallback scans, not
misses. False rejects `b` likewise cost only latency (they trigger a scan
that re-finds the same evidence). This is the sense in which the formula
"achieves 100%": the guarantee is carried by construction (verbatim store +
decidable check + deterministic scan), not by the learned components.

### The five conditions, and how MemLedger meets each

| Condition | Mechanism |
|---|---|
| `W = 1` | Denominator discipline (`docs/claims.md`): only queries whose evidence was written. Writes are append-only, never model-rewritten. |
| `S = 1` | Lossless host-resident ledger / event log; eviction from GPU ≠ deletion. Adversarial deletion is reported as a separate number. |
| `a = 0` | Verifier is a decidable predicate: exact/normalized string equality against the cited span (identifiers), or equality with deterministic replay (state). |
| `F = 1` | Hash/trie index over the ledger enumerates all postings for a key; replay from the nearest checkpoint is a function of the log. |
| `X = 1` | Answer is *copied* from the span / read off the replayed state — the exact answer path in `ledger.py` — never generated. |

### Per recall class

| Class | Verifier | Scan | `a` | `X` | 100%? |
|---|---|---|---|---|---|
| A. Exact identifier | string/hash equality vs span | index lookup | 0 | 1 (copy) | **Yes, by theorem** |
| C. Non-commutative state | replay equality | checkpoint + replay log | 0 | 1 (replayed state) | **Yes, by theorem** |
| B. Conceptual paraphrase | learned judge | exhaustive scoring | > 0 | < 1 (generation) | **No — bounded below** |

## 4. Corollaries

**Budget decoupling.** `R` above does not contain the GPU working-set size.
The 68 MB budget only has to hold the fast path (sparse KV + state + sketch
+ router scratch); the lossless store lives on host/disk at
`O(N · bytes/token)` of *text/log* (~4–16 MB per 4M tokens), not KV. Shrinking
the GPU budget lowers `r`, which raises `tau` and therefore latency — recall
on classes A/C is unchanged. Total memory is still accounted separately per
`docs/claims.md`; the claim is about GPU-resident bytes, never total bytes.

**Impossibility boundary (class B).** If `a > 0` and `r < 1`, loss is at
least `(1−r)·a > 0`. For open-ended paraphrase queries there is no sound
decidable verifier and extraction is generative (`X < 1`), so 100% is
unreachable at any fixed budget; the honest target remains 90–98%
(`PLAN.md` §2). Independent fast probes still help through
`r_union = 1 − ∏(1−r_i)` (independence assumed; otherwise
`max r_i ≤ r_union ≤ min(1, Σ r_i)`), but that raises `r`, it does not
close the `(1−r)·a·(1−X)` gap.

**Inverse design.** Given a target recall and an imperfect verifier, the
required fast-path recall is `required_fast_recall()` /

```
r ≥ 1 − (1 − R_target/(W·S·X)) / a        (for F = 1, b arbitrary)
```

e.g. `R = 0.995` with `a = 0.05` needs `r = 0.90`. With `a = 0` every `r`
works and the design variable becomes the fallback budget:
choose `r` so `tau = 1 − r ≤ (T_budget − T_fast)/T_scan` (class A scan is an
index lookup, class C scan is replay, class B scan is the expensive one).

## 5. Worked examples (from `ClosureRecall`, verified 2026-12-23)

| Case | Parameters | R | tau (fallback) |
|---|---|---:|---:|
| A exact-ID, router 90% | `r=.90, a=0` | **1.000** | 0.100 |
| A exact-ID, router 50% | `r=.50, a=0` | **1.000** | 0.500 |
| A, imperfect verifier | `r=.90, a=.05, b=.02` | 0.995 | 0.113 |
| C state, neural fast path 80% | `r=.80, a=0` | **1.000** | 0.200 (replays) |
| B conceptual (multi-probe) | `r=.95, a=.20, b=.10, X=.96` | 0.950 | 0.135 |

Read the second row as the formula's point: halving router quality does not
cost a single recall point — it quintuples the fallback rate.

## 6. Reporting consequences

Every "100%" claim must now name its five factors (as in `docs/claims.md`):
denominator (`W`=1 by definition), retention (`S`), verifier type (`a`),
scan completeness (`F`), extraction mode (`X`), plus the measured fallback
rate `tau` and the GPU/host/disk split. A result with `tau` unreported has
not demonstrated the theorem — it has only demonstrated a fast path.
