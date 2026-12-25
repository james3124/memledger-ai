# Claim definitions

Every reported number must include context length, model, benchmark, denominator,
memory accounting (GPU / host / disk separately), routing mode (oracle or learned), and
fallback rate. The 7–68 MB figure is always labeled **GPU-resident working set**, never
total memory.

## Recall classes

| Class | Guarantee | Mechanism |
|---|---|---|
| Exact identifier | 100% on the defined denominator, if the evidence was written and the identifier is resolvable | Verbatim ledger + exact index + verification/fallback |
| Conceptual paraphrase | High recall target (90–98%), no guarantee | Summary sketch + dense retrieval + sparse KV |
| Non-commutative state | 100% by construction on the benchmark | Event log + checkpoint/replay; neural state is the fast path |

The denominator is part of the claim: queries whose evidence was written and is
answerable. Eviction and adversarial deletion are reported separately.

The formula behind these classes is Verbatim-Closure Recall
(`docs/recall-formula.md`, calculator `src/memledger/eval/recall_formula.py`):
`R = W·S·X·(1 − (1−r)·a − (1−F)·tau)`. Classes A and C reach 100% because
their verifier is decidable (`a = 0`) over a lossless store — router quality
then costs latency (`tau = 1 − r`), not recall. Class B has no such verifier,
so its loss is at least `(1−r)·a > 0`.

## Claim ladder

| Level | Claim | Evidence |
|---|---|---|
| L1 | 10–64× KV reduction at <1% quality drop | RULER, LongBench, 128K–1M |
| L2 | 100–1,000× with hybrid memory at 1M–4M | exact / concept / state suites |
| L3 | 10,000×+ GPU working set with paged exact store | memory accounting, oracle-vs-learned routing |
| L4 | 100% exact-ID and state recall on closed suites | verifiable benchmark + fallback |

## Routing

Report two numbers for every recall result:

- **oracle routing**: the router is given the correct memory source. This measures storage.
- **learned routing**: the real system. The gap to oracle is the research problem.

## Reporting template

```
model:            1.5B hybrid v0
context:          4,194,304 tokens
benchmark:        NIAH-ID (n=500)
recall:           99.2% (496/500)
routing:          learned (oracle 100.0%)
fallback rate:    0.8%
GPU working set:  67.4 MiB
host exact store: 41.2 GiB
disk:             0 GiB
throughput:       ... tok/s prefill, ... tok/s decode
```
