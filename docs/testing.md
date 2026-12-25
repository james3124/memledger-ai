# Testing strategy

The claim is "100% exact recall" for defined classes. Tests must therefore
separate three things: exactness by construction, approximation bounds, and
learned behavior. A single accuracy number cannot do that.

## Test pyramid

### Level 0 — invariants and equivalence (highest value)

Properties that must hold for any config:

| Invariant | Test |
|---|---|
| Incremental == full forward | attention, latent attention, GLA, hybrid |
| Padded == unpadded on valid positions | key-validity mask |
| Speculative decode == greedy exact | draft/verify loop |
| Host paging conserves tokens | `store.n_tokens + cache.length == tokens_seen` |
| Quantized cache is bit-packed and indexable | 2/4/8-bit gather, concat, eviction |
| Memory prefix is never cached | cache length equals text length |
| Cache budget is a hard cap | every layer, every step |

### Level 1 — operators and error bounds

- RoPE: relative-position property.
- Quantization: `|x - x_hat| <= max|x| / (2 q_max)`, packing shapes, dtype.
- GLA: chunked form equals a naive recurrence; state carry across calls.
- Eviction: keep-set size, recency window, modular objective.
- Ledger: exact lookup, normalization, latest-value preference, unknown ids.

### Level 2 — budget tests

Memory is asserted, not just reported:

- `bytes/token` for each cache configuration matches the formula.
- 4M context accounting: GQA 24 GiB, latent 4-bit 2.2 GiB, ledger tens of MB.
- Inference footprint under 900 MB: weights + working set + ledger + runtime.
- CI fails if a change pushes a preset over its budget.

### Level 3 — behavioral benchmarks

These need a trained model and have denominators:

- **Exact-ID recall**: NIAH-ID exact string match, reported as `k/n`.
- **Conceptual paraphrase**: zero-keyword queries, judge-calibrated accuracy.
- **State invariants**: EventBench final-state equality, stratified by events.
- **Oracle vs learned routing**: two numbers, always.

### Level 4 — ablations

Remove one component at a time: latent KV, quantization, bounded cache, GLA
layers, memory prefix, ledger, sketch, router. Report the delta, not just the
absolute.

### Level 5 — claim reproduction

One command per paper table, fixed seeds, pinned environment, and a script that
regenerates every reported number.

## What can be tested today

| Claim | Status |
|---|---|
| Exact-ID answer from the ledger is verbatim | **unit test, no model needed** |
| Bounded cache never exceeds its budget | test |
| Quantization error bound | test |
| Latent/quantized/paged cache equivalence | test |
| Speculative decode equals greedy | test |
| Conceptual recall via the LM | needs training |
| State invariants via the LM | needs training |
| 68 MB at 4M, 1.5B | needs the 1.5B model |

The first row is the important one: 100% exact-ID recall is a property of the
memory path, testable without a trained LM. The LM is only responsible for the
conceptual and state paths.

## Golden rules

1. Every "100%" test defines its denominator.
2. Report oracle routing and learned routing separately.
3. Assert memory budgets; do not just print them.
4. Never claim a result from a training run that did not finish.
5. A failing long run is data: log the prediction, not only the score.

## Commands

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/train_smoke.py --steps 5
PYTHONPATH=src python3 scripts/train_niah.py --steps 100 --n-samples 1024
```
