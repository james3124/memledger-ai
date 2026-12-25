"""Overfit one fixed batch to check the 50M training loop.

This is a plumbing test, not a real experiment: random tokens, no tokenizer, no
memory modules. It answers one question: can the 50M model forward, backward,
and reduce loss on CPU or GPU?
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.hybrid import MemLedgerLM, count_parameters  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = preset_50m()
    model = MemLedgerLM(cfg).to(args.device)
    print(f"parameters: {count_parameters(model):,}")
    print(f"config: {cfg}")

    x = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), device=args.device)
    y = torch.full_like(x, -100)
    y[:, :-1] = x[:, 1:]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    start = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        out = model(x, targets=y)
        out.loss.backward()
        opt.step()
        if step == 1 or step % max(1, args.steps // 5) == 0:
            elapsed = time.time() - start
            print(f"step {step:>4}  loss {out.loss.item():.4f}  {elapsed / step:.2f}s/step")


if __name__ == "__main__":
    main()
