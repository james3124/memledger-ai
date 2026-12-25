"""Microbenchmark of the memory-hierarchy latency on CPU.

A relative profile, not a paper number: it shows where time goes in the exact
path, the bounded cache, and the host store.
"""

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.data.tokenizer import ByteTokenizer  # noqa: E402
from memledger.ledger import TokenLedger, answer_exact  # noqa: E402
from memledger.models.attention import LayerKVCache  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.opmech import attention_readout, kv_prune  # noqa: E402
from memledger.models.paging import HostKVStore  # noqa: E402
from memledger.router import route_query  # noqa: E402


def timed(fn, repeats: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples) * 1e6  # microseconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spans", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows: list[tuple[str, float]] = []

    ledger = TokenLedger(tokenizer=ByteTokenizer().encode)
    for i in range(args.spans):
        ledger.add(f"span {i}", identifiers=[f"svc-{i:06x}"], value=f"tok-{i:08x}")
    ids = [f"svc-{i:06x}" for i in range(args.spans)]
    pool = [rng.choice(ids) for _ in range(args.repeats)]
    cursor = 0

    def next_id() -> str:
        nonlocal cursor
        value = pool[cursor % len(pool)]
        cursor += 1
        return value

    rows.append(("ledger.lookup", timed(lambda: ledger.lookup(next_id()), args.repeats)))
    rows.append(
        ("ledger.answer_exact", timed(lambda: answer_exact(ledger, next_id()), args.repeats))
    )
    rows.append(
        (
            "router.route_query",
            timed(
                lambda: route_query(f"What is the token for {next_id()}?", ledger),
                args.repeats,
            ),
        )
    )
    print(f"ledger: {len(ledger):,} spans, {ledger.nbytes:,} bytes")

    cfg = preset_50m()
    cache = LayerKVCache(
        k=torch.randn(1, cfg.n_kv_heads, 2048, cfg.head_dim),
        v=torch.randn(1, cfg.n_kv_heads, 2048, cfg.head_dim),
        score=torch.rand(1, 2048),
        budget=512,
        window=64,
    )
    probe = torch.randn(1, cfg.n_heads, cfg.head_dim)
    kv_repeats = max(10, args.repeats // 10)
    rows.append(("kv.prune 2048->512", timed(lambda: kv_prune(cache), kv_repeats)))
    rows.append(("kv.readout 2048", timed(lambda: attention_readout(cache, probe), kv_repeats)))

    store = HostKVStore()
    for _ in range(100):
        store.put(
            (
                torch.randn(64, cfg.n_kv_heads, cfg.head_dim),
                torch.randn(64, cfg.n_kv_heads, cfg.head_dim),
            )
        )
    query = torch.randn(cfg.n_kv_heads, cfg.head_dim)
    rows.append(("host.search 100 blocks", timed(lambda: store.search(query), kv_repeats)))
    block_id = store.ids()[0]
    rows.append(("host.get", timed(lambda: store.get(block_id), args.repeats)))
    fetch_ids = list(store.ids()[:8])
    rows.append(("host.fetch 8 blocks", timed(lambda: store.fetch(fetch_ids), kv_repeats)))

    width = max(len(name) for name, _ in rows)
    print(f"{'op'.ljust(width)}  {'median us':>12}")
    for name, value in rows:
        print(f"{name.ljust(width)}  {value:>12.1f}")


if __name__ == "__main__":
    main()
