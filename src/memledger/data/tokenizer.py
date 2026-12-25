"""A dependency-free tokenizer for synthetic experiments.

UTF-8 bytes, vocabulary of 256, no special tokens. The NIAH answer is followed
by a newline, which doubles as the end-of-generation signal.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ByteTokenizer:
    vocab_size: int = 256
    pad_id: int = 0

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")
