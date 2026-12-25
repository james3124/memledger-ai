"""Exact verbatim ledger: the non-lossy tier of the memory hierarchy.

The ledger stores token spans, their text, and exact identifier indexes. It
deliberately stores no KV cache: KV for a retrieved span is recomputed on demand
and discarded. At 4M tokens the ledger is tens of MB, while the KV cache for the
same context is gigabytes.

Postings are append-only lists (span ids increase monotonically), so lookup
does not sort. The latest value per identifier is kept in a separate index, so
``answer_exact`` is O(1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence


def normalize_identifier(value: str) -> str:
    return " ".join(value.strip().casefold().split())


@dataclass(frozen=True)
class Span:
    span_id: int
    tokens: tuple[int, ...]
    text: str
    source: str = ""
    identifiers: tuple[str, ...] = ()
    value: str | None = None


@dataclass(frozen=True)
class ExactAnswer:
    identifier: str
    value: str
    span_id: int
    source: str = ""


class TokenLedger:
    def __init__(self, tokenizer: Callable[[str], Sequence[int]] | None = None):
        self.tokenizer = tokenizer
        self._spans: dict[int, Span] = {}
        self._raw: dict[str, list[int]] = {}
        self._normalized: dict[str, list[int]] = {}
        self._latest_raw: dict[str, int] = {}
        self._latest_normalized: dict[str, int] = {}
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._spans)

    def add(
        self,
        text: str,
        identifiers: Iterable[str] = (),
        tokens: Sequence[int] | None = None,
        source: str = "",
        value: str | None = None,
    ) -> int:
        if tokens is None:
            if self.tokenizer is None:
                tokens = text.encode("utf-8")
            else:
                tokens = self.tokenizer(text)
        tokens = tuple(int(t) for t in tokens)
        identifiers = tuple(dict.fromkeys(identifiers))

        span_id = self._next_id
        self._next_id += 1
        self._spans[span_id] = Span(span_id, tokens, text, source, identifiers, value)

        raw_seen: set[str] = set()
        normalized_seen: set[str] = set()
        for identifier in identifiers:
            if identifier not in raw_seen:
                raw_seen.add(identifier)
                self._raw.setdefault(identifier, []).append(span_id)
                if value is not None:
                    self._latest_raw[identifier] = span_id
            normalized = normalize_identifier(identifier)
            if normalized not in normalized_seen:
                normalized_seen.add(normalized)
                self._normalized.setdefault(normalized, []).append(span_id)
                if value is not None:
                    self._latest_normalized[normalized] = span_id
        return span_id

    def lookup(self, identifier: str, normalize: bool = True) -> list[Span]:
        if normalize:
            index, key = self._normalized, normalize_identifier(identifier)
        else:
            index, key = self._raw, identifier
        return [self._spans[i] for i in index.get(key, ())]

    def latest(self, identifier: str, normalize: bool = True) -> Span | None:
        if normalize:
            index, key = self._latest_normalized, normalize_identifier(identifier)
        else:
            index, key = self._latest_raw, identifier
        span_id = index.get(key)
        return None if span_id is None else self._spans[span_id]

    def get(self, span_id: int) -> Span:
        return self._spans[span_id]

    def spans(self) -> tuple[Span, ...]:
        return tuple(self._spans[i] for i in sorted(self._spans))

    @property
    def n_tokens(self) -> int:
        return sum(len(span.tokens) for span in self._spans.values())

    @property
    def nbytes(self) -> int:
        text_bytes = sum(len(span.text.encode("utf-8")) for span in self._spans.values())
        value_bytes = sum(
            len(span.value.encode("utf-8")) for span in self._spans.values() if span.value
        )
        token_bytes = 4 * self.n_tokens  # int32 tokens

        def index_bytes(index: dict[str, list[int]]) -> int:
            return sum(
                len(key.encode("utf-8")) + 8 * len(postings)
                for key, postings in index.items()
            )

        def latest_bytes(index: dict[str, int]) -> int:
            return sum(len(key.encode("utf-8")) + 8 for key in index)

        return (
            text_bytes
            + value_bytes
            + token_bytes
            + index_bytes(self._raw)
            + index_bytes(self._normalized)
            + latest_bytes(self._latest_raw)
            + latest_bytes(self._latest_normalized)
        )


def answer_exact(
    ledger: TokenLedger, identifier: str, normalize: bool = True
) -> ExactAnswer | None:
    """Verbatim answer for an identifier, or None if no stored value matches.

    This path does not involve the language model: the answer is copied from
    the ledger. It is exact by construction.
    """
    span = ledger.latest(identifier, normalize=normalize)
    if span is None or span.value is None:
        return None
    return ExactAnswer(
        identifier=identifier,
        value=span.value,
        span_id=span.span_id,
        source=span.source,
    )
