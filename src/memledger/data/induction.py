"""Minimal induction task: [A][B] ... [A] -> [B].

A single distractor-free test for the circuit that identifier recall needs.
Sequences are single-letter tokens; the answer is the token that followed the
earlier occurrence of the query token.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer

ALPHABET = "abcdefghijklmnop"


@dataclass(frozen=True)
class InductionItem:
    input_ids: torch.Tensor
    targets: torch.Tensor
    prompt_ids: torch.Tensor
    answer: str


class InductionDataset(Dataset):
    def __init__(
        self,
        n_samples: int = 1024,
        seed: int = 0,
        length: int = 32,
        vocab: int = 8,
        max_len: int = 256,
        tokenizer: ByteTokenizer | None = None,
    ):
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1")
        if length < 2:
            raise ValueError("length must be at least 2")
        if not 2 <= vocab <= len(ALPHABET):
            raise ValueError(f"vocab must be in [2, {len(ALPHABET)}]")
        self.n_samples = n_samples
        self.seed = seed
        self.length = length
        self.vocab = vocab
        self.max_len = max_len
        self.tokenizer = tokenizer or ByteTokenizer()

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> InductionItem:
        rng = random.Random(self.seed + index * 100_003)
        query, target = rng.sample(range(self.vocab), 2)
        alphabet = [token for token in range(self.vocab) if token != query]

        sequence = [rng.choice(alphabet) for _ in range(self.length)]
        position = rng.randrange(self.length)
        sequence[position] = query
        if position + 1 == self.length:
            sequence.append(target)
        else:
            sequence[position + 1] = target
        sequence.append(query)  # the query that must be matched

        letters = [ALPHABET[token] for token in sequence]
        prompt = " ".join(letters) + " ->"
        answer = ALPHABET[target]
        completion = f" {answer}\n"

        prompt_ids = self.tokenizer.encode(prompt)
        completion_ids = self.tokenizer.encode(completion)
        if len(prompt_ids) + len(completion_ids) > self.max_len:
            raise ValueError("sample longer than max_len")

        targets = [-100] * (len(prompt_ids) - 1) + completion_ids + [-100]
        return InductionItem(
            input_ids=torch.tensor(prompt_ids + completion_ids, dtype=torch.long),
            targets=torch.tensor(targets, dtype=torch.long),
            prompt_ids=torch.tensor(prompt_ids, dtype=torch.long),
            answer=answer,
        )
