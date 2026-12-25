"""Torch dataset for NIAH-ID.

The prompt is everything up to ``Answer:``; the target is the answer plus a
newline. Prompt positions are masked with -100 so the loss is measured on the
answer only. Sequences are right-padded, which is safe because the causal mask
means padding after the answer cannot affect the answer's loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .generators.niah_id import generate_niah_id

from .tokenizer import ByteTokenizer
from .word_tokenizer import WordTokenizer


def synthetic_corpus(
    n_sentences: int = 1,
    n_needles: int = 1,
    value_digits: int = 2,
    size: int = 256,
) -> list[str]:
    texts = []
    for i in range(size):
        sample = generate_niah_id(
            seed=i,
            n_sentences=n_sentences,
            n_needles=n_needles,
            value_digits=value_digits,
        )
        texts.append(
            f"{sample.prompt}\n\nQuestion: {sample.question}\nAnswer: {sample.answer}"
        )
    return texts


def build_tokenizer(
    kind: str,
    n_sentences: int = 1,
    n_needles: int = 1,
    value_digits: int = 2,
) -> ByteTokenizer | WordTokenizer:
    if kind == "byte":
        return ByteTokenizer()
    if kind == "word":
        return WordTokenizer.fit(
            synthetic_corpus(n_sentences, n_needles, value_digits)
        )
    raise ValueError(f"unknown tokenizer {kind!r}")


@dataclass(frozen=True)
class NiahItem:
    input_ids: torch.Tensor
    targets: torch.Tensor
    prompt_ids: torch.Tensor
    answer: str
    target_id: str
    oracle_prompt_ids: torch.Tensor
    question: str


class NiahDataset(Dataset):
    def __init__(
        self,
        n_samples: int = 1024,
        seed: int = 0,
        n_sentences: int = 64,
        n_needles: int = 8,
        max_len: int = 1024,
        tokenizer: ByteTokenizer | WordTokenizer | None = None,
        value_digits: int = 8,
    ):
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        self.n_samples = n_samples
        self.seed = seed
        self.n_sentences = n_sentences
        self.n_needles = n_needles
        self.max_len = max_len
        self.tokenizer = tokenizer or ByteTokenizer()
        self.value_digits = value_digits

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> NiahItem:
        for attempt in range(32):
            sample = generate_niah_id(
                seed=self.seed + index * 100_003 + attempt,
                n_sentences=self.n_sentences,
                n_needles=self.n_needles,
                value_digits=self.value_digits,
            )
            prompt = f"{sample.prompt}\n\nQuestion: {sample.question}\nAnswer:"
            completion = f" {sample.answer}\n"
            prompt_ids = self.tokenizer.encode(prompt)
            completion_ids = self.tokenizer.encode(completion)
            if len(prompt_ids) + len(completion_ids) <= self.max_len:
                target = next(
                    needle
                    for needle in sample.needles
                    if needle.needle_id == sample.target_id
                )
                oracle_text = (
                    f"The access token for {target.needle_id} ({target.service}) "
                    f"is {target.value}.\n\nQuestion: {sample.question}\nAnswer:"
                )
                # Next-token alignment: logits at position i predict input[i+1].
                # Train on the last prompt position and the completion, then
                # mask the final position (nothing follows it).
                targets = [-100] * (len(prompt_ids) - 1) + completion_ids + [-100]
                return NiahItem(
                    input_ids=torch.tensor(prompt_ids + completion_ids, dtype=torch.long),
                    targets=torch.tensor(targets, dtype=torch.long),
                    prompt_ids=torch.tensor(prompt_ids, dtype=torch.long),
                    answer=sample.answer,
                    target_id=sample.target_id,
                    oracle_prompt_ids=torch.tensor(
                        self.tokenizer.encode(oracle_text), dtype=torch.long
                    ),
                    question=sample.question,
                )
        raise RuntimeError(
            f"sample {index} did not fit in max_len={self.max_len}; "
            "lower n_sentences or raise max_len"
        )


def collate_niah(items: list[NiahItem]) -> dict[str, torch.Tensor]:
    max_len = max(len(item.input_ids) for item in items)
    input_ids = torch.zeros((len(items), max_len), dtype=torch.long)
    targets = torch.full((len(items), max_len), -100, dtype=torch.long)
    for row, item in enumerate(items):
        length = len(item.input_ids)
        input_ids[row, :length] = item.input_ids
        targets[row, :length] = item.targets
    return {"input_ids": input_ids, "targets": targets}
