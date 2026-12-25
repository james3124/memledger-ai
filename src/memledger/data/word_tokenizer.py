"""Word+character tokenizer for the synthetic tasks.

Words are single tokens, hex identifiers split into a prefix and one token per
digit/letter, and whitespace runs are kept verbatim so decoding is lossless.
This is a controlled tokenization ablation, not the final BPE.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence

TOKEN_PATTERN = re.compile(r"\s+|[A-Za-z]+|\d|[^\sA-Za-z0-9]")
PAD = "<pad>"


class WordTokenizer:
    def __init__(self, vocab: Sequence[str]):
        if not vocab or vocab[0] != PAD:
            raise ValueError(f"vocabulary must start with {PAD!r}")
        self.tokens = tuple(vocab)
        self._index = {token: i for i, token in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)
        self.pad_id = 0

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def fit(cls, texts: Iterable[str]) -> "WordTokenizer":
        counts: Counter[str] = Counter()
        chars: set[str] = set(string.printable)
        for text in texts:
            tokens = TOKEN_PATTERN.findall(text)
            counts.update(tokens)
            for token in tokens:
                chars.update(token)

        vocab = [PAD]
        for token, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if token not in vocab:
                vocab.append(token)
        for char in sorted(chars):
            if char not in vocab:
                vocab.append(char)
        return cls(vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in TOKEN_PATTERN.findall(text):
            if token in self._index:
                ids.append(self._index[token])
            else:
                for char in token:
                    ids.append(self._index[char])
        return ids

    def decode(self, ids) -> str:
        return "".join(self.tokens[int(i)] for i in ids)
