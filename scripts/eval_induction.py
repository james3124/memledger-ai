"""Evaluate a MemLedger checkpoint on held-out induction samples."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.data.induction import InductionDataset  # noqa: E402
from memledger.data.tokenizer import ByteTokenizer  # noqa: E402
from memledger.models.checkpoint import load_checkpoint_model  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.hybrid import MemLedgerLM  # noqa: E402


@torch.no_grad()
def generate_answer(
    model: MemLedgerLM,
    tokenizer: ByteTokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int | None = None,
    answer: str | None = None,
) -> str:
    if max_new_tokens is None:
        max_new_tokens = len(tokenizer.encode(" " + (answer or "") + "\n")) if answer else 3
    cur = prompt_ids.unsqueeze(0)
    past = None
    generated: list[int] = []
    for _ in range(max_new_tokens):
        out = model(cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        generated.append(int(nxt.item()))
        cur = nxt
        if int(nxt.item()) == ord("\n"):
            break
    return tokenizer.decode(generated)


@torch.no_grad()
def evaluate(
    model: MemLedgerLM,
    dataset: InductionDataset,
    samples: int = 32,
    show: int = 3,
) -> dict[str, float | int]:
    tokenizer = dataset.tokenizer
    count = min(samples, len(dataset))
    hits = 0
    prefix_total = 0.0
    token_total = 0.0
    for i in range(count):
        item = dataset[i]
        target_ids = tokenizer.encode(" " + item.answer + "\n")
        raw = generate_answer(
            model, tokenizer, item.prompt_ids, len(target_ids), item.answer
        )
        generated = tokenizer.encode(raw)
        matched = 0
        prefix = 0
        still_prefix = True
        for j, expected in enumerate(target_ids):
            got = generated[j] if j < len(generated) else None
            if got == expected:
                matched += 1
                if still_prefix:
                    prefix += 1
            else:
                still_prefix = False
        hits += raw.strip() == item.answer
        prefix_total += prefix / len(target_ids)
        token_total += matched / len(target_ids)
        if i < show:
            print(f"  pred={raw.strip()!r}  answer={item.answer!r}")
    return {
        "samples": count,
        "exact": hits / count if count else 0.0,
        "correct": hits,
        "mean_prefix": prefix_total / count if count else 0.0,
        "mean_token_acc": token_total / count if count else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10_000_000)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--show", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    tokenizer = ByteTokenizer()
    dataset = InductionDataset(
        n_samples=args.samples,
        seed=args.seed,
        length=args.length,
        vocab=args.vocab,
        max_len=args.max_len,
        tokenizer=tokenizer,
    )
    default_cfg = preset_50m(vocab_size=tokenizer.vocab_size, max_seq_len=args.max_len)
    model, checkpoint = load_checkpoint_model(args.checkpoint, default_cfg, args.device)
    print(f"checkpoint step: {checkpoint.get('step')}")
    print(f"loop passes: {model.cfg.loop_plan()}")
    result = evaluate(model, dataset, args.samples, args.show)
    result["checkpoint"] = str(args.checkpoint)
    result["step"] = checkpoint.get("step")
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
