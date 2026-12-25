"""Train the 50M model on NIAH-ID and report exact-match recall.

This is the first end-to-end memory-recall experiment: a byte-level prompt with
planted identifier/value pairs, a masked answer-only loss, and greedy decoding
scored by exact string match.
"""

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from memledger.data.induction import InductionDataset  # noqa: E402
from memledger.data.niah import NiahDataset, build_tokenizer, collate_niah  # noqa: E402
from memledger.data.tokenizer import ByteTokenizer  # noqa: E402
from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.hybrid import MemLedgerLM, count_parameters  # noqa: E402
from memledger.train.optim import RAdam  # noqa: E402


def cycle(loader):
    while True:
        yield from loader


@dataclass
class EvalResult:
    exact: float
    mean_prefix: float
    mean_token_acc: float


def learning_rate_at(
    step: int,
    peak_lr: float,
    total_steps: int,
    warmup: int = 10,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
) -> float:
    """Linear warmup, then constant, cosine, linear, or WSqD decay."""
    if peak_lr < 0:
        raise ValueError("peak_lr must be non-negative")
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if schedule not in ("constant", "cosine", "linear", "wsqd"):
        raise ValueError(f"unknown schedule {schedule!r}")

    if warmup and step <= warmup:
        return peak_lr * step / warmup
    if schedule == "constant":
        return peak_lr

    min_lr = peak_lr * min_lr_ratio
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    if schedule == "linear":
        return peak_lr + (min_lr - peak_lr) * progress
    if schedule == "cosine":
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    # WSqD: shifted inverse-square-root base, then a final linear cooldown
    # over the last 20% of the post-warmup horizon.
    cooldown_start = warmup + int(0.8 * max(1, total_steps - warmup))

    def inverse_sqrt(at_step: int) -> float:
        elapsed = max(0, at_step - warmup)
        return peak_lr / math.sqrt(1.0 + elapsed / (warmup + 1))

    if step < cooldown_start:
        return inverse_sqrt(step)
    start_lr = inverse_sqrt(cooldown_start)
    cooldown_progress = min(
        1.0, max(0.0, (step - cooldown_start) / max(1, total_steps - cooldown_start))
    )
    return start_lr + (min_lr - start_lr) * cooldown_progress


def update_ema(current: float | None, value: float, decay: float = 0.98) -> float:
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0, 1)")
    return float(value) if current is None else decay * current + (1.0 - decay) * value


def targets_for_batch(batch, tokenizer, loss_mode: str) -> torch.Tensor:
    if loss_mode == "full":
        input_ids = batch["input_ids"]
        shifted = torch.full_like(input_ids, -100)
        shifted[:, :-1] = input_ids[:, 1:]
        pad_mask = (input_ids == tokenizer.pad_id) | (shifted == tokenizer.pad_id)
        return shifted.masked_fill(pad_mask, -100)
    return batch["targets"]


def parse_layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"invalid layer list {value!r}") from exc
    if not layers:
        raise ValueError("at least one auxiliary layer is required")
    return layers


def parse_segments(value: str) -> tuple[tuple[int, int, int], ...]:
    if not value.strip():
        return ()
    segments = []
    for part in value.split(","):
        fields = part.split(":")
        if len(fields) != 3:
            raise ValueError(f"loop segment must be start:end:passes, got {part!r}")
        try:
            segments.append(tuple(int(field.strip()) for field in fields))
        except ValueError as exc:
            raise ValueError(f"invalid loop segment {part!r}") from exc
    return tuple(segments)


def exit_loss(
    model: MemLedgerLM, output, targets: torch.Tensor
) -> torch.Tensor:
    """Loss from intermediate loop-pass exits, excluding the final application."""
    if output.hidden_states is None:
        raise ValueError("output_hidden_states=True is required")
    total_applications = len(output.hidden_states) - 1
    indices = [
        idx for idx in model.pass_end_hidden_indices() if idx != total_applications
    ]
    if not indices:
        return torch.zeros((), device=targets.device, dtype=torch.float32)
    losses = []
    for idx in indices:
        logits = model.lm_head(model.norm(output.hidden_states[idx]))
        losses.append(
            F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        )
    return torch.stack(losses).mean()


def auxiliary_loss(
    model: MemLedgerLM,
    output,
    targets: torch.Tensor,
    layers: tuple[int, ...],
) -> torch.Tensor:
    """Early-exit loss: tied LM head applied to intermediate residual states."""
    if output.hidden_states is None:
        raise ValueError("output_hidden_states=True is required")
    losses = []
    for layer_idx in layers:
        if not 0 <= layer_idx < len(output.hidden_states):
            raise ValueError(f"auxiliary layer {layer_idx} out of range")
        hidden = output.hidden_states[layer_idx]
        logits = model.lm_head(model.norm(hidden))
        losses.append(
            F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        )
    return torch.stack(losses).mean()


@torch.no_grad()
def fixed_validation_loss(
    model: MemLedgerLM,
    dataset,
    tokenizer,
    loss_mode: str,
    device: str,
    n_samples: int = 16,
) -> float:
    """Loss on the same first samples every time, for a stable trend line."""
    count = min(n_samples, len(dataset))
    if count < 1:
        raise ValueError("dataset is empty")
    batch = collate_niah([dataset[i] for i in range(count)])
    batch = {key: value.to(device) for key, value in batch.items()}
    was_training = model.training
    model.eval()
    try:
        out = model(batch["input_ids"], targets=targets_for_batch(batch, tokenizer, loss_mode))
        return float(out.loss)
    finally:
        model.train(was_training)


@torch.no_grad()
def exact_match(
    model: MemLedgerLM,
    dataset: NiahDataset,
    n: int,
    device: str,
    max_new_tokens: int | None = None,
    show: int = 0,
) -> EvalResult:
    tokenizer = dataset.tokenizer
    model.eval()
    hits = 0
    prefix_total = 0.0
    token_total = 0.0
    count = min(n, len(dataset))
    examples: list[tuple[str, str]] = []
    use_cache = model.cfg.loop_passes == 1
    for i in range(count):
        item = dataset[i]
        cur = item.prompt_ids.unsqueeze(0).to(device)
        full = cur
        past = None
        generated: list[int] = []
        target_ids = tokenizer.encode(" " + item.answer + "\n")
        generation_limit = max_new_tokens or len(target_ids)
        for _ in range(generation_limit):
            if use_cache:
                out = model(cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
            else:
                out = model(full)
            nxt = out.logits[:, -1:].argmax(-1)
            generated.append(int(nxt.item()))
            cur = nxt
            full = torch.cat((full, nxt), dim=1)
            if int(nxt.item()) == ord("\n"):
                break
        raw = tokenizer.decode(generated)
        target = target_ids
        matched = 0
        prefix = 0
        still_prefix = True
        for j, expected_token in enumerate(target):
            got = generated[j] if j < len(generated) else None
            if got == expected_token:
                matched += 1
                if still_prefix:
                    prefix += 1
            else:
                still_prefix = False
        hits += raw.strip() == item.answer
        prefix_total += prefix / len(target)
        token_total += matched / len(target)
        examples.append((raw, item.answer))
    model.train()
    for pred, answer in examples[:show]:
        print(f"  pred={pred!r}  answer={answer!r}")
    return EvalResult(
        exact=hits / count,
        mean_prefix=prefix_total / count,
        mean_token_acc=token_total / count,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--optimizer", choices=("adamw", "radam"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--schedule",
        choices=("constant", "cosine", "linear", "wsqd"),
        default="linear",
    )
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--task", choices=("niah", "induction"), default="niah")
    parser.add_argument("--induction-length", type=int, default=32)
    parser.add_argument("--induction-vocab", type=int, default=8)
    parser.add_argument("--n-sentences", type=int, default=64)
    parser.add_argument("--n-needles", type=int, default=8)
    parser.add_argument("--value-digits", type=int, default=8)
    parser.add_argument("--tokenizer", choices=("byte", "word"), default="byte")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--n-samples", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--show-eval", type=int, default=3, help="print this many predictions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-on-train", action="store_true")
    parser.add_argument("--loss-mode", choices=("answer", "full"), default="answer")
    parser.add_argument("--aux-loss", type=float, default=0.0)
    parser.add_argument("--aux-layers", default="1,2")
    parser.add_argument("--loop-passes", type=int, default=1)
    parser.add_argument("--loop-start", type=int, default=0)
    parser.add_argument("--loop-end", type=int, default=0)
    parser.add_argument("--loop-segments", default="")
    parser.add_argument("--exit-loss", type=float, default=0.0)
    parser.add_argument("--linear-every", type=int, default=0)
    parser.add_argument("--gla-init", choices=("constant", "dami"), default="constant")
    parser.add_argument("--gla-max-timescale", type=float, default=4096.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.task == "niah":
        tokenizer = build_tokenizer(
            args.tokenizer, args.n_sentences, args.n_needles, args.value_digits
        )
    else:
        tokenizer = ByteTokenizer()
    print(
        f"task: {args.task}  tokenizer: {args.tokenizer}  vocab: {tokenizer.vocab_size}"
    )
    cfg = preset_50m(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_len,
        loop_passes=args.loop_passes,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_segments=parse_segments(args.loop_segments),
        linear_attention_every=args.linear_every,
        gla_init_mode=args.gla_init,
        gla_max_timescale=args.gla_max_timescale,
    )
    aux_layers = parse_layers(args.aux_layers)
    if args.aux_loss < 0:
        raise ValueError("--aux-loss must be non-negative")
    if any(not 0 <= layer_idx <= cfg.n_layers for layer_idx in aux_layers):
        raise ValueError("auxiliary layer index out of range")
    model = MemLedgerLM(cfg).to(args.device)
    print(f"auxiliary loss: weight={args.aux_loss} layers={aux_layers}")
    print(f"parameters: {count_parameters(model):,}")
    print(f"config: {cfg}")

    if args.task == "niah":
        common = dict(
            n_sentences=args.n_sentences,
            n_needles=args.n_needles,
            max_len=args.max_len,
            tokenizer=tokenizer,
            value_digits=args.value_digits,
        )
        train_set = NiahDataset(n_samples=args.n_samples, seed=0, **common)
        eval_set = (
            train_set
            if args.eval_on_train
            else NiahDataset(
                n_samples=max(args.eval_samples, 1), seed=10_000_000, **common
            )
        )
    else:
        common = dict(
            length=args.induction_length,
            vocab=args.induction_vocab,
            max_len=args.max_len,
            tokenizer=tokenizer,
        )
        train_set = InductionDataset(n_samples=args.n_samples, seed=0, **common)
        eval_set = (
            train_set
            if args.eval_on_train
            else InductionDataset(
                n_samples=max(args.eval_samples, 1), seed=10_000_000, **common
            )
        )
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_niah,
        drop_last=False,
    )

    if args.optimizer == "radam":
        opt = RAdam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    print(
        f"optimizer: {args.optimizer}  lr: {args.lr}  schedule: {args.schedule}  "
        f"min-lr-ratio: {args.min_lr_ratio}  warmup: {args.warmup}"
    )

    checkpoint_path = (
        Path(args.checkpoint_dir) / f"{args.task}-{args.optimizer}.pt"
        if args.checkpoint_dir
        else None
    )
    start_step = 1
    if args.resume and checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        saved = ckpt.get("args", {})
        for key in (
            "task",
            "n_sentences",
            "n_needles",
            "max_len",
            "optimizer",
            "lr",
            "batch_size",
            "value_digits",
            "tokenizer",
            "loss_mode",
            "aux_loss",
            "aux_layers",
            "schedule",
            "min_lr_ratio",
            "warmup",
            "loop_passes",
            "loop_start",
            "loop_end",
            "loop_segments",
            "exit_loss",
            "linear_every",
            "gla_init",
            "gla_max_timescale",
            "seed",
            "induction_length",
            "induction_vocab",
            "weight_decay",
            "grad_clip",
        ):
            if key in saved and getattr(args, key) != saved[key]:
                raise ValueError(
                    f"checkpoint mismatch on {key}: saved {saved[key]!r}, now {getattr(args, key)!r}"
                )
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"]) + 1
        torch.set_rng_state(ckpt["rng"])
        print(f"resumed at step {start_step}")

    if args.gla_init == "dami" and start_step == 1:
        calibration_batches = []
        for batch in loader:
            calibration_batches.append(
                {
                    "input_ids": batch["input_ids"],
                    "attention_mask": batch["input_ids"] != tokenizer.pad_id,
                }
            )
            if len(calibration_batches) >= 4:
                break
        model.calibrate_gla_biases(calibration_batches)
        print(f"calibrated DAMI gate biases on {len(calibration_batches)} batches")

    model.train()
    ema_loss: float | None = None
    start = time.time()
    for step, batch in zip(range(start_step, args.steps + 1), cycle(loader)):
        batch = {k: v.to(args.device) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        targets = targets_for_batch(batch, tokenizer, args.loss_mode)
        use_hidden = args.aux_loss > 0 or args.exit_loss > 0
        out = model(
            batch["input_ids"],
            targets=targets,
            output_hidden_states=use_hidden,
        )
        total_loss = out.loss
        aux_value = 0.0
        if args.aux_loss > 0:
            aux = auxiliary_loss(model, out, targets, aux_layers)
            aux_value = float(aux.detach())
            total_loss = total_loss + args.aux_loss * aux
        if args.exit_loss > 0:
            total_loss = total_loss + args.exit_loss * exit_loss(
                model, out, targets
            )
        batch_loss = float(out.loss.detach())
        ema_loss = update_ema(ema_loss, batch_loss)
        total_loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        lr_now = learning_rate_at(
            step,
            args.lr,
            args.steps,
            warmup=args.warmup,
            min_lr_ratio=args.min_lr_ratio,
            schedule=args.schedule,
        )
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.step()

        if step == 1 or step % max(1, args.steps // 10) == 0:
            elapsed = time.time() - start
            val_loss = fixed_validation_loss(
                model,
                eval_set,
                tokenizer,
                args.loss_mode,
                args.device,
            )
            print(
                f"step {step:>5}  loss {batch_loss:.4f}  ema {ema_loss:.4f}  "
                f"val {val_loss:.4f}  aux {aux_value:.4f}  lr {lr_now:.2e}  "
                f"{elapsed / step:.2f}s/step"
            )

        if step % args.eval_every == 0 or step == args.steps:
            result = exact_match(
                model, eval_set, args.eval_samples, args.device, show=args.show_eval
            )
            print(
                f"step {step:>5}  exact-match {result.exact:.3f}  "
                f"prefix {result.mean_prefix:.2f}  "
                f"token-acc {result.mean_token_acc:.3f}  "
                f"({args.eval_samples} samples)"
            )

        if (
            checkpoint_path is not None
            and args.checkpoint_every
            and step % args.checkpoint_every == 0
        ):
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = checkpoint_path.with_name(checkpoint_path.name + ".tmp")
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "args": vars(args),
                    "config": asdict(model.cfg),
                },
                temporary_path,
            )
            temporary_path.replace(checkpoint_path)


if __name__ == "__main__":
    main()
