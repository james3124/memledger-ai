"""Rule-based router v0.

The cheapest correct policy for a query that names a stored identifier is to
answer from the exact ledger and never run the LM. The router only decides
where to look; it never generates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .ledger import TokenLedger

IDENTIFIER_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9]+)+\b")


@dataclass(frozen=True)
class Route:
    source: str  # "ledger" or "lm"
    identifier: str | None = None


def extract_identifiers(text: str) -> list[str]:
    """Hyphenated identifier-like strings, in order, without duplicates."""
    return list(dict.fromkeys(IDENTIFIER_RE.findall(text)))


def route_query(query: str, ledger: TokenLedger) -> Route:
    for identifier in extract_identifiers(query):
        if ledger.lookup(identifier):
            return Route("ledger", identifier)
    return Route("lm")
