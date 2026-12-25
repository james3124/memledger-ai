"""Needle-in-a-haystack with exact identifiers (NIAH-ID).

Each needle binds a unique identifier to a value. The question names the
identifier and the answer is the exact value, so scoring is string equality and
the denominator is unambiguous.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

FILLER_SENTENCES = (
    "The build log was rotated at midnight.",
    "A cold front moved across the valley.",
    "The scheduler retried the batch twice.",
    "She copied the notes into a smaller notebook.",
    "The archive holds twelve years of correspondence.",
    "Latency dropped after the index was rebuilt.",
    "The garden was quiet except for the sprinkler.",
    "He checked the manifest before sealing the crate.",
    "The train was late by seven minutes.",
    "A new revision of the map was published.",
    "The kitchen smelled of bread and coffee.",
    "The queue drained faster than expected.",
    "They walked the long way around the lake.",
    "The printer jammed on the third page.",
    "A window was left open during the storm.",
    "The backup finished without a warning.",
)

SERVICES = (
    "billing",
    "auth",
    "search",
    "ingest",
    "export",
    "scheduler",
    "gateway",
    "indexer",
)


@dataclass(frozen=True)
class Needle:
    needle_id: str
    service: str
    value: str
    position: int


@dataclass(frozen=True)
class NiahSample:
    prompt: str
    question: str
    answer: str
    target_id: str
    needles: tuple[Needle, ...]
    length_sentences: int

    def render(self) -> str:
        return f"{self.prompt}\n\nQuestion: {self.question}\nAnswer:"


def _unique_id(rng: random.Random, used: set[str]) -> str:
    while True:
        candidate = f"svc-{rng.getrandbits(24):06x}"
        if candidate not in used:
            used.add(candidate)
            return candidate


def _unique_value(rng: random.Random, used: set[str], digits: int = 8) -> str:
    while True:
        candidate = f"tok-{rng.getrandbits(4 * digits):0{digits}x}"
        if candidate not in used:
            used.add(candidate)
            return candidate


def generate_niah_id(
    seed: int = 0,
    n_sentences: int = 256,
    n_needles: int = 8,
    ask: int | None = None,
    value_digits: int = 8,
) -> NiahSample:
    """Generate one deterministic NIAH-ID sample.

    ``n_sentences`` is the haystack length in sentences, ``n_needles`` the
    number of identifier/value pairs, and ``ask`` the index of the needle that
    the question targets (``None`` picks one at random).
    """
    if n_sentences < 1:
        raise ValueError("n_sentences must be at least 1")
    if not 1 <= n_needles <= n_sentences:
        raise ValueError("need 1 <= n_needles <= n_sentences")
    if ask is not None and not 0 <= ask < n_needles:
        raise ValueError("ask out of range")
    if value_digits < 1:
        raise ValueError("value_digits must be at least 1")
    if n_needles > 16**value_digits:
        raise ValueError("not enough distinct values for n_needles")

    rng = random.Random(seed)
    positions = sorted(rng.sample(range(n_sentences), n_needles))

    used_ids: set[str] = set()
    used_values: set[str] = set()
    needles = []
    for position in positions:
        needles.append(
            Needle(
                needle_id=_unique_id(rng, used_ids),
                service=rng.choice(SERVICES),
                value=_unique_value(rng, used_values, value_digits),
                position=position,
            )
        )

    target = needles[ask if ask is not None else rng.randrange(n_needles)]

    haystack = [rng.choice(FILLER_SENTENCES) for _ in range(n_sentences)]
    for needle in needles:
        haystack[needle.position] = (
            f"The access token for {needle.needle_id} ({needle.service}) is {needle.value}."
        )

    return NiahSample(
        prompt=" ".join(haystack),
        question=f"What is the access token for {target.needle_id}?",
        answer=target.value,
        target_id=target.needle_id,
        needles=tuple(needles),
        length_sentences=n_sentences,
    )
