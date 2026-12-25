"""Measure VCR factors on NIAH-ID: 50M fast path + exact ledger verifier."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.data.niah import NiahDataset, build_tokenizer  # noqa: E402
from memledger.eval.closure import measure_closure  # noqa: E402
from memledger.ledger import TokenLedger, answer_exact  # noqa: E402
from memledger.models.checkpoint import load_checkpoint_model  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402
from memledger.router import Route, route_query  # noqa: E402


@torch.no_grad()
def fast_answer(model, tokenizer, prompt_ids, max_new_tokens=12):
    cur = prompt_ids.unsqueeze(0)
    past = None
    generated = []
    for _ in range(max_new_tokens):
        out = model(cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        generated.append(int(nxt))
        cur = nxt
        if int(nxt) == ord("\n"):
            break
    return tokenizer.decode(generated)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--n-sentences", type=int, default=4)
    parser.add_argument("--n-needles", type=int, default=2)
    parser.add_argument("--value-digits", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=10_000_000)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--tokenizer", choices=("byte", "word"), default="byte")
    parser.add_argument("--route-first", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = build_tokenizer(
        args.tokenizer, args.n_sentences, args.n_needles, args.value_digits
    )
    dataset = NiahDataset(
        n_samples=args.samples,
        seed=args.seed,
        n_sentences=args.n_sentences,
        n_needles=args.n_needles,
        value_digits=args.value_digits,
        max_len=args.max_len,
        tokenizer=tokenizer,
    )

    cfg = preset_50m(vocab_size=tokenizer.vocab_size, max_seq_len=args.max_len)
    model, checkpoint = load_checkpoint_model(args.checkpoint, cfg)
    print(f"checkpoint step: {checkpoint.get('step')}")

    fast, expected = [], []
    routed = 0
    lm_seconds = 0.0
    for i in range(len(dataset)):
        item = dataset[i]
        ledger = TokenLedger(tokenizer=tokenizer.encode)
        ledger.add("exact evidence", identifiers=[item.target_id], value=item.answer)
        exact = answer_exact(ledger, item.target_id)
        expected.append(None if exact is None else exact.value)

        route = (
            route_query(item.question, ledger)
            if args.route_first
            else Route("lm")
        )
        if route.source == "ledger" and exact is not None:
            fast.append(exact.value)
            routed += 1
        else:
            start = time.perf_counter()
            fast.append(
                fast_answer(model, tokenizer, item.prompt_ids, args.max_new_tokens)
            )
            lm_seconds += time.perf_counter() - start
        print(
            f"  [{i}] id={item.target_id} route={route.source} "
            f"expected={expected[-1]!r} fast={fast[-1]!r}"
        )

    if args.route_first:
        print(
            f"route-first: {routed}/{len(dataset)} to ledger, "
            f"{len(dataset) - routed} LM calls, {lm_seconds:.3f}s in the LM"
        )
    print(measure_closure(fast, expected).summary())


if __name__ == "__main__":
    main()
