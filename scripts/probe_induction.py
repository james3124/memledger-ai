"""Layer-wise induction probes for MemLedgerLM.

Trains a frozen-backbone linear classifier on the residual stream after the
embedding and every decoder layer. The target is the induction answer letter.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from memledger.data.induction import ALPHABET, InductionDataset  # noqa: E402
from memledger.data.tokenizer import ByteTokenizer  # noqa: E402
from memledger.eval.probing import collect_activations, probe_layers  # noqa: E402
from memledger.models.checkpoint import load_checkpoint_model  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.hybrid import MemLedgerLM  # noqa: E402


def load_dataset(n_samples, seed, length, vocab, max_len, tokenizer):
    dataset = InductionDataset(
        n_samples=n_samples,
        seed=seed,
        length=length,
        vocab=vocab,
        max_len=max_len,
        tokenizer=tokenizer,
    )
    prompts = [dataset[i].prompt_ids for i in range(len(dataset))]
    labels = [ALPHABET.index(dataset[i].answer) for i in range(len(dataset))]
    return prompts, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--train-samples", type=int, default=256)
    parser.add_argument("--test-samples", type=int, default=128)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(0)
    tokenizer = ByteTokenizer()
    cfg = preset_50m(vocab_size=tokenizer.vocab_size, max_seq_len=args.max_len)
    if args.checkpoint:
        model, checkpoint = load_checkpoint_model(args.checkpoint, cfg, args.device)
        print(f"checkpoint step: {checkpoint.get('step')}")
    else:
        model = MemLedgerLM(cfg).to(args.device).eval()
        print("checkpoint: none (random-init baseline)")

    train_prompts, train_labels = load_dataset(
        args.train_samples, 0, args.length, args.vocab, args.max_len, tokenizer
    )
    test_prompts, test_labels = load_dataset(
        args.test_samples,
        10_000_000,
        args.length,
        args.vocab,
        args.max_len,
        tokenizer,
    )

    print(f"collecting train activations: {len(train_prompts)}")
    train = collect_activations(model, train_prompts, train_labels, args.device)
    print(f"collecting test activations: {len(test_prompts)}")
    test = collect_activations(model, test_prompts, test_labels, args.device)

    print(f"{'layer':>5}  {'train':>8}  {'test':>8}  {'loss':>10}")
    results = probe_layers(
        train, test, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay
    )
    for result in results:
        label = "emb" if result.layer == 0 else str(result.layer)
        print(
            f"{label:>5}  {result.train_accuracy:>8.3f}  "
            f"{result.test_accuracy:>8.3f}  {result.train_loss:>10.4f}"
        )


if __name__ == "__main__":
    main()
