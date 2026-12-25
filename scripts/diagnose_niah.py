"""Inspect one NIAH sample: teacher-forced token accuracy and greedy output.

Answers the question the aggregate exact-match cannot: does the model predict
the answer tokens when the correct prefix is supplied, and where does it first
diverge?
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.data.niah import NiahDataset, build_tokenizer  # noqa: E402
from memledger.models.checkpoint import load_checkpoint_model  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-sentences", type=int, default=1)
    parser.add_argument("--n-needles", type=int, default=1)
    parser.add_argument("--value-digits", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--tokenizer", choices=("byte", "word"), default="byte")
    args = parser.parse_args()

    tokenizer = build_tokenizer(
        args.tokenizer, args.n_sentences, args.n_needles, args.value_digits
    )
    dataset = NiahDataset(
        n_samples=args.index + 1,
        seed=args.seed,
        n_sentences=args.n_sentences,
        n_needles=args.n_needles,
        value_digits=args.value_digits,
        max_len=args.max_len,
        tokenizer=tokenizer,
    )
    item = dataset[args.index]

    cfg = preset_50m(vocab_size=tokenizer.vocab_size, max_seq_len=args.max_len)
    model, checkpoint = load_checkpoint_model(args.checkpoint, cfg)
    print(f"checkpoint step: {checkpoint.get('step')}")

    completion = tokenizer.encode(" " + item.answer + "\n")
    prompt_ids = item.oracle_prompt_ids if args.oracle else item.prompt_ids
    prompt = prompt_ids.unsqueeze(0)
    full = torch.cat((prompt, torch.tensor([completion])), dim=1)

    with torch.no_grad():
        logits = model(full).logits

    print("target id:", item.target_id)
    print("prompt tail:", repr(tokenizer.decode(prompt_ids.tolist())[-180:]))
    print("answer:", repr(item.answer), "completion:", repr(tokenizer.decode(completion)))

    start = prompt.shape[1] - 1
    for j, target in enumerate(completion):
        position = start + j
        probs = logits[0, position].softmax(-1)
        top = probs.topk(5)
        pred = int(logits[0, position].argmax())
        print(
            f"  token {j}: target={tokenizer.decode([target])!r} "
            f"pred={tokenizer.decode([pred])!r} match={pred == target} "
            f"p(target)={probs[target].item():.4f}"
        )
        if j < 2:
            print(
                "    top5:",
                [
                    (tokenizer.decode([int(i)]), round(float(v), 4))
                    for v, i in zip(top.values, top.indices)
                ],
            )

    cur = prompt
    past = None
    generated = []
    with torch.no_grad():
        for _ in range(args.new_tokens):
            out = model(cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
            generated.append(int(nxt))
            cur = nxt
            if int(nxt) == ord("\n"):
                break
    print("greedy raw:", repr(tokenizer.decode(generated)))


if __name__ == "__main__":
    main()
