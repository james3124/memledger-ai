# MemLedger

A budgeted, verifiable memory hierarchy for long-horizon language models.

MemLedger is a research prototype for budgeted memory hierarchies in long-horizon
language models. It combines a 50M-class hybrid transformer with bounded KV caches,
quantization, sparse/hierarchical attention, looped refinement, and an exact verbatim
text ledger. Exact-identifier recall is provided by the ledger/verifier path;
conceptual recall remains a learned, measured objective.

This is a research prototype. See `PLAN.md` for the full plan and `docs/claims.md` for how
claims are defined and reported.

## Layout

```
PLAN.md                 research plan
paper/main.md           paper draft (results TBD)
docs/claims.md          claim definitions and reporting rules
src/memledger/          python package
  eval/efficiency.py    memory accounting (GPU / host / disk, bytes per token, ratios)
  models/               transformer backbone, 50M / tiny presets
  data/                 byte tokenizer, NIAH dataset
  data/generators/      synthetic long-context tasks with exact ground truth
scripts/                train_smoke.py, train_niah.py
tests/                  unit tests (stdlib unittest)
```

## Quickstart

Install the package, then run the tests or training scripts:

```bash
pip install memledger-ai
# or, from a source checkout:
pip install .
python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/train_smoke.py --steps 5
```

The only runtime dependency is PyTorch. Training scripts remain in `scripts/`;
the installable library is under `src/memledger/`.

## Status

M0 in progress:

- [x] memory calculator
- [x] claim definitions
- [x] generators: NIAH-ID, register machine
- [x] 50M backbone (GQA, RoPE, SwiGLU, incremental KV cache)
- [x] latent KV (MLA-style) cache
- [x] 2/4/8-bit KV cache quantization
- [x] gated linear-attention layers with fixed-size state
- [x] bounded KV cache with importance eviction
- [x] host paging of evicted KV blocks
- [x] external memory prefix
- [x] OpMech order-gap control primitives
- [x] RAdam optimizer
- [x] exact answer path (verbatim ledger copy)
- [x] closed-form parameter count + inference footprint budget
- [x] byte tokenizer + NIAH dataset
- [ ] 50M training smoke test
- [ ] full-KV reference numbers at 32K/128K
- [ ] tokenizer decision for the real model
- [ ] data pipeline smoke test
- [ ] 150M proxy model scaffold
