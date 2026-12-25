"""Locked tokenizer choice for the 1.5B target model.

Decision (2026-12-25): use a 65,536-token byte-level BPE vocabulary for both
the 50M-class model and the 1.5B target instead of reusing an open tokenizer.
The 1.5B target keeps the tied input/output embedding at 134.2M parameters
(268.4 MB at 16-bit), about 8.6% of the 1.56B model. The 50M geometry
(``d_model=512``) has a 33.6M-parameter (64 MiB) tied embedding and totals
about 79.2M parameters with the 64K vocabulary. A typical 128K open vocabulary
would roughly double the embedding tax; training the 64K tokenizer on the
planned 10B-token sample is the better schedule trade.
"""

from __future__ import annotations

from dataclasses import dataclass

REAL_MODEL_TOKENIZER = "byte-level-bpe"
REAL_MODEL_VOCAB_SIZE = 65_536
TOKENIZER_DECISION = "train-64k-byte-level-bpe"
TOKENIZER_SAMPLE_TOKENS = 10_000_000_000


@dataclass(frozen=True)
class EmbeddingCost:
    """Parameter and storage cost of a model's input/output embedding.

    With tied embeddings the output projection reuses the input matrix, so one
    ``vocab_size * d_model`` matrix is counted; otherwise two are counted.
    """

    vocab_size: int
    d_model: int
    tied: bool = True
    weight_bits: float = 16.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.weight_bits <= 0:
            raise ValueError("weight_bits must be positive")
        if not isinstance(self.tied, bool):
            raise ValueError("tied must be a bool")

    @property
    def parameter_count(self) -> int:
        matrices = 1 if self.tied else 2
        return matrices * self.vocab_size * self.d_model

    @property
    def nbytes(self) -> int:
        return int(self.parameter_count * self.weight_bits / 8.0)

    def share_of(self, total_parameters: int) -> float:
        if total_parameters <= 0:
            raise ValueError("total_parameters must be positive")
        return self.parameter_count / total_parameters


def embedding_cost(
    vocab_size: int,
    d_model: int,
    *,
    tied: bool = True,
    weight_bits: float = 16.0,
) -> EmbeddingCost:
    """Compute embedding parameter/storage cost for one candidate vocabulary."""
    return EmbeddingCost(
        vocab_size=vocab_size,
        d_model=d_model,
        tied=tied,
        weight_bits=weight_bits,
    )


def embedding_cost_table(
    d_model: int = 2048,
    vocab_sizes: tuple[int, ...] = (8192, 16_384, 32_768, 65_536, 131_072),
    *,
    tied: bool = True,
    weight_bits: float = 16.0,
) -> tuple[EmbeddingCost, ...]:
    """Candidate vocabularies on equal footing for a tokenizer decision."""
    if not vocab_sizes:
        raise ValueError("vocab_sizes must not be empty")
    return tuple(
        embedding_cost(
            vocab_size,
            d_model,
            tied=tied,
            weight_bits=weight_bits,
        )
        for vocab_size in vocab_sizes
    )
