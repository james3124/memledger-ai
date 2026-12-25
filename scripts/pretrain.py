"""Streaming pretraining for MemLedgerLM on Hugging Face text data.

Default dataset: HuggingFaceFW/fineweb-edu sample-10BT, streamed so Colab
does not need to download the full 28.5 GB sample. Training stops by step
count, so only the streamed prefix actually consumed is downloaded.

A byte-level BPE tokenizer is trained on an initial sample of documents (or
loaded from --tokenizer-path) and saved next to the checkpoints.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

from memledger.models.config import preset_50m  # noqa: E402
from memledger.models.hybrid import MemLedgerLM, count_parameters  # noqa: E402
from train_niah import learning_rate_at, parse_segments  # noqa: E402


def encode_text(tokenizer, text: str) -> list[int]:
    result = tokenizer.encode(text)
    return result.ids if hasattr(result, "ids") else list(result)


def train_bpe_tokenizer(documents: Iterable[str], vocab_size: int, path: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<pad>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(documents, trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def iter_documents(dataset_id: str, config_name: str, text_field: str, local_text_file: str | None = None):
    if local_text_file:
        with open(local_text_file, encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if text:
                    yield text
        return

    from datasets import load_dataset

    dataset = load_dataset(dataset_id, name=config_name or None, split="train", streaming=True)
    for row in dataset:
        text = row.get(text_field)
        if text:
            yield text


def token_blocks(
    documents: Iterable[str], tokenizer, seq_len: int
) -> Iterator[list[int]]:
    """Pack tokenized documents into blocks of length seq_len + 1."""
    pad_id = tokenizer.token_to_id("<pad>") if hasattr(tokenizer, "token_to_id") else 0
    eos_id = tokenizer.token_to_id("<eos>") if hasattr(tokenizer, "token_to_id") else 10
    if eos_id is None:
        eos_id = 10
    buffer: list[int] = []
    width = seq_len + 1
    for document in documents:
        buffer.extend(encode_text(tokenizer, document))
        buffer.append(eos_id)
        while len(buffer) >= width:
            yield buffer[:width]
            buffer = buffer[width:]
    # The partial tail is dropped; the stream is effectively unbounded.


def make_batch(blocks: list[list[int]], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.tensor(blocks, dtype=torch.long, device=device)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


class PretrainStream(Dataset):
    """Iterable-style stream exposed through fixed-size token blocks."""

    def __init__(self, blocks: Iterator[list[int]]):
        self._iterator = iter(blocks)
        self._cache: list[list[int]] = []

    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> list[int]:
        return next(self._iterator)


def download_parquet_files(
    dataset_id: str, config_name: str, max_files: int, local_dir: Path
) -> list[Path]:
    from huggingface_hub import hf_hub_download, list_repo_files

    prefix = "sample/10BT/" if config_name == "sample-10BT" else (f"{config_name}/" if config_name else "")
    files = sorted(
        name
        for name in list_repo_files(dataset_id, repo_type="dataset")
        if name.startswith(prefix) and name.endswith(".parquet")
    )
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No parquet files found under {prefix!r} in {dataset_id}")
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for name in files:
        print(f"downloading {name}")
        downloaded.append(
            Path(hf_hub_download(dataset_id, filename=name, repo_type="dataset", local_dir=str(local_dir)))
        )
    return downloaded


def iter_file_documents(files: list[Path], text_field: str):
    from datasets import load_dataset

    dataset = load_dataset("parquet", data_files=[str(p) for p in files], split="train")
    for row in dataset:
        text = row.get(text_field)
        if text:
            yield text


def write_tokenized_dataset(
    documents: Iterable[str],
    tokenizer,
    seq_len: int,
    output_path: Path,
    max_documents: int = 0,
) -> dict:
    import numpy as np

    vocab_size = tokenizer.get_vocab_size() if hasattr(tokenizer, "get_vocab_size") else getattr(tokenizer, "vocab_size", 256)
    dtype = np.uint16 if vocab_size <= 65535 else np.int32
    eos_id = tokenizer.token_to_id("<eos>") if hasattr(tokenizer, "token_to_id") else 10
    if eos_id is None:
        eos_id = 10
    width = seq_len + 1
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    buffer: list[int] = []
    blocks = 0
    docs = 0
    with open(temporary, "wb") as handle:
        for document in documents:
            docs += 1
            buffer.extend(encode_text(tokenizer, document))
            buffer.append(eos_id)
            while len(buffer) >= width:
                handle.write(np.array(buffer[:width], dtype=dtype).tobytes())
                buffer = buffer[width:]
                blocks += 1
            if max_documents and docs >= max_documents:
                break
    temporary.replace(output_path)
    metadata = {
        "blocks": blocks,
        "tokens": blocks * width,
        "documents": docs,
        "seq_len": seq_len,
        "vocab_size": int(vocab_size),
        "dtype": np.dtype(dtype).name,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return metadata


def iter_tokenized_blocks(path: Path, seq_len: int, seed: int = 42):
    import numpy as np

    metadata = json.loads(path.with_suffix(".json").read_text())
    dtype = np.dtype(metadata["dtype"])
    data = np.memmap(path, dtype=dtype, mode="r").reshape(-1, seq_len + 1)
    if len(data) == 0:
        raise ValueError("tokenized dataset is empty")
    rng = random.Random(seed)
    while True:
        order = list(range(len(data)))
        rng.shuffle(order)
        for index in order:
            yield data[index].tolist()


def save_checkpoint(path: Path, model, optimizer, step: int, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(model.cfg),
            "extra": extra,
        },
        temporary,
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--config-name", default="sample-10BT")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--local-text-file", default=None)
    parser.add_argument("--tokenizer-path", default="/content/memledger-tokenizer/tokenizer.json")
    parser.add_argument("--tokenizer-docs", type=int, default=20000)
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--schedule", choices=("constant", "cosine", "linear", "wsqd"), default="linear")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--linear-every", type=int, default=4)
    parser.add_argument("--gla-init", choices=("constant", "dami"), default="dami")
    parser.add_argument("--gla-max-timescale", type=float, default=4096.0)
    parser.add_argument("--loop-segments", default="0:6:1,6:12:2")
    parser.add_argument("--exit-loss", type=float, default=0.0)
    parser.add_argument("--checkpoint-dir", default="/content/checkpoints/pretrain")
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--use-tokenized-data", action="store_true")
    parser.add_argument("--data-dir", default="/content/datasets/fineweb-edu-sample")
    parser.add_argument("--download-files", type=int, default=7)
    parser.add_argument("--tokenized-path", default="/content/memledger-data/train.bin")
    parser.add_argument("--max-documents", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_path = checkpoint_dir / "pretrain-adamw.pt"
    tokenizer_path = Path(args.tokenizer_path)

    from tokenizers import Tokenizer

    if args.prepare_data:
        if args.local_text_file:
            all_documents = iter_documents(
                args.dataset, args.config_name, args.text_field, args.local_text_file
            )
        else:
            files = download_parquet_files(
                args.dataset,
                args.config_name,
                args.download_files,
                Path(args.data_dir),
            )
            print(f"downloaded {len(files)} parquet files to {args.data_dir}")
            all_documents = iter_file_documents(files, args.text_field)

        if tokenizer_path.exists():
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            document_stream = all_documents
        else:
            print(f"training BPE tokenizer on first {args.tokenizer_docs} documents")
            sample_docs: list[str] = []
            for document in all_documents:
                sample_docs.append(document)
                if len(sample_docs) >= args.tokenizer_docs:
                    break
            tokenizer = train_bpe_tokenizer(sample_docs, args.vocab_size, tokenizer_path)

            def chained_documents():
                yield from sample_docs
                yield from all_documents

            document_stream = chained_documents()

        metadata = write_tokenized_dataset(
            document_stream,
            tokenizer,
            args.seq_len,
            Path(args.tokenized_path),
            max_documents=args.max_documents,
        )
        print(f"tokenized dataset: {args.tokenized_path} {metadata}")
        return

    documents = iter_documents(
        args.dataset, args.config_name, args.text_field, args.local_text_file
    )

    if tokenizer_path.exists():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        print(f"loaded tokenizer: {tokenizer_path} vocab={tokenizer.get_vocab_size()}")
        document_stream = documents
    else:
        print(f"training BPE tokenizer on first {args.tokenizer_docs} documents")
        sample_docs: list[str] = []
        document_stream_items = []
        for document in documents:
            sample_docs.append(document)
            document_stream_items.append(document)
            if len(sample_docs) >= args.tokenizer_docs:
                break
        tokenizer = train_bpe_tokenizer(sample_docs, args.vocab_size, tokenizer_path)
        print(f"saved tokenizer: {tokenizer_path} vocab={tokenizer.get_vocab_size()}")
        # Continue with documents already consumed for tokenizer training.
        def chained():
            yield from document_stream_items
            yield from documents

        document_stream = chained()

    cfg = preset_50m(
        vocab_size=tokenizer.get_vocab_size(),
        max_seq_len=args.seq_len,
        linear_attention_every=args.linear_every,
        gla_init_mode=args.gla_init,
        gla_max_timescale=args.gla_max_timescale,
        loop_segments=parse_segments(args.loop_segments),
    )
    model = MemLedgerLM(cfg).to(args.device)
    print(f"parameters: {count_parameters(model):,}")
    print(f"config: {cfg}")

    start_step = 1
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"]) + 1
        print(f"resumed at step {start_step}")

    def make_block_iter():
        if args.use_tokenized_data:
            return iter_tokenized_blocks(Path(args.tokenized_path), args.seq_len, args.seed)
        return token_blocks(document_stream, tokenizer, args.seq_len)

    block_iter = make_block_iter()
    if args.gla_init == "dami" and start_step == 1:
        calibration_batches = []
        for _ in range(4):
            try:
                calibration_batches.append(next(block_iter))
            except StopIteration:
                break
        if calibration_batches:
            inputs = torch.tensor(
                [block[:-1] for block in calibration_batches],
                dtype=torch.long,
                device=args.device,
            )
            model.calibrate_gla_biases([inputs])
            print(f"calibrated DAMI biases on {len(calibration_batches)} batches")
            if args.use_tokenized_data:
                block_iter = make_block_iter()

    model.train()
    ema_loss: float | None = None
    start_time = time.time()
    tokens_seen = 0

    for step in range(start_step, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(args.grad_accum):
            blocks = [next(block_iter) for _ in range(args.batch_size)]
            inputs, targets = make_batch(blocks, args.device)
            tokens_seen += inputs.numel()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"):
                out = model(
                    inputs,
                    targets=targets,
                    output_hidden_states=args.exit_loss > 0,
                )
                loss = out.loss / args.grad_accum
                if args.exit_loss > 0:
                    from train_niah import exit_loss as compute_exit_loss

                    loss = loss + args.exit_loss * compute_exit_loss(model, out, targets) / args.grad_accum
            loss.backward()
            total_loss += float(loss.detach()) * args.grad_accum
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
        for group in optimizer.param_groups:
            group["lr"] = lr_now
        optimizer.step()

        if step == 1 or step % 10 == 0:
            ema_loss = total_loss if ema_loss is None else 0.98 * ema_loss + 0.02 * total_loss
            elapsed = time.time() - start_time
            print(
                f"step {step:>5}  loss {total_loss:.4f}  ema {ema_loss:.4f}  "
                f"lr {lr_now:.2e}  tokens {tokens_seen/1e6:.2f}M  {elapsed/step:.2f}s/step",
                flush=True,
            )

        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                step,
                {"dataset": args.dataset, "config_name": args.config_name, "tokens_seen": tokens_seen},
            )
            print(f"saved checkpoint: {checkpoint_path}", flush=True)

    save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        args.steps,
        {"dataset": args.dataset, "config_name": args.config_name, "tokens_seen": tokens_seen},
    )
    print(f"saved final checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
