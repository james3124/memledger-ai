r"""Verbatim-Closure Recall (VCR): when 100% recall is achievable, and at what cost.

For a query whose evidence was written to a lossless store, split the system into
a fast (learned/compressed) path and a verified fallback path:

    fast path --verifier--> accept answer          (probability ``fast`` it is right)
                           \-> reject -> exhaustive scan / replay -> copy answer

Let ``false_accept`` be P(verifier accepts | fast answer is wrong). Every fast
miss that is rejected reaches the exhaustive scan, which over a lossless
verbatim ledger (exact identifiers) or event log (state) is deterministic.
Composing the paths exactly (law of total probability, no independence
assumption) gives, with W/S/X/F defined on :class:`ClosureRecall`:

    R = W * S * X * (1 - (1 - r) * a - (1 - F) * tau),
    tau = r * b + (1 - r) * (1 - a)          # fallback (trigger) rate

where r = P(fast path correct), a = false-accept rate, b = false-reject rate.

Consequences:

- Decidable verifier (a = 0: exact string/hash equality, or replay equality),
  lossless store (W = S = 1), verbatim extraction (X = 1), complete scan
  (F = 1)  ==>  R = 1 for *any* fast-path recall r, even r = 0. Router quality
  leaves the recall numerator and reappears only in latency:
  E[T] = T_fast + tau * T_scan, with tau = 1 - r when a = b = 0.
- If a > 0 and r < 1 (open-ended/conceptual queries, where no sound decidable
  verifier exists), loss is at least (1 - r) * a > 0: 100% is unreachable at
  any fixed budget. See ``docs/recall-formula.md`` for the derivation.

This module is the calculator for that formula; it makes no empirical claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


def _check_probability(name: str, value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


@dataclass(frozen=True)
class ClosureRecall:
    """One query class under the Verbatim-Closure Recall formula.

    All fields are probabilities in [0, 1], each read conditionally on the
    previous stage succeeding:

    - ``write``: evidence is written to the exact store. 1 by definition on
      the closed denominator in ``docs/claims.md``.
    - ``store``: evidence survives (no eviction/corruption) until query time.
    - ``fast``: fast path (router + retrieval + sparse KV / neural state)
      returns the correct evidence.
    - ``false_accept``: verifier accepts a wrong fast answer. 0 iff the
      verifier is a sound decidable predicate (string/hash/replay equality).
    - ``false_reject``: verifier rejects a correct fast answer. Affects
      latency only, never recall.
    - ``scan``: exhaustive scan/replay finds the evidence once triggered.
      1 for a hash-index lookup over a verbatim ledger or deterministic
      replay of an append-only event log.
    - ``extract``: answer is correct given the evidence was found. 1 for a
      verbatim copy / replay output; < 1 for free-form generation.
    """

    fast: float
    false_accept: float = 0.0
    false_reject: float = 0.0
    write: float = 1.0
    store: float = 1.0
    scan: float = 1.0
    extract: float = 1.0

    def __post_init__(self) -> None:
        for name in ("fast", "false_accept", "false_reject", "write", "store", "scan", "extract"):
            object.__setattr__(self, name, _check_probability(name, getattr(self, name)))

    @property
    def fallback_rate(self) -> float:
        """P(verifier rejects) = r*b + (1-r)*(1-a): the exhaustive-scan rate."""
        r, a, b = self.fast, self.false_accept, self.false_reject
        return r * b + (1.0 - r) * (1.0 - a)

    @property
    def bracket(self) -> float:
        """P(correct | written and stored), before extraction: 1 - loss terms."""
        loss = (1.0 - self.fast) * self.false_accept
        loss += (1.0 - self.scan) * self.fallback_rate
        return 1.0 - loss

    def recall(self) -> float:
        """Overall recall R = W * S * X * bracket."""
        return self.write * self.store * self.extract * self.bracket

    def loss(self) -> float:
        return 1.0 - self.recall()

    def is_exact(self) -> bool:
        """True iff recall is exactly 1 (within float equality of the factors)."""
        return self.recall() == 1.0

    def expected_latency(self, t_fast: float, t_scan: float) -> float:
        """E[T] = T_fast + tau * T_scan. Worst case is ``t_fast + t_scan``."""
        if t_fast < 0 or t_scan < 0:
            raise ValueError("latencies must be non-negative")
        return t_fast + self.fallback_rate * t_scan


def required_fast_recall(
    target: float,
    *,
    false_accept: float = 0.0,
    false_reject: float = 0.0,
    write: float = 1.0,
    store: float = 1.0,
    scan: float = 1.0,
    extract: float = 1.0,
) -> float:
    """Smallest fast-path recall r achieving ``target`` recall, other terms fixed.

    The bracket is linear in r, from ``(1-a)*scan`` at r=0 to
    ``1-(1-scan)*b`` at r=1, so the inversion is exact. Raises ``ValueError``
    if the target is unreachable even at the better endpoint (this requires
    a loss in write/store/extract, or in scan combined with b>0: with
    scan=1 and write=store=extract=1, r=1 always reaches any target <= 1).
    """
    target = _check_probability("target", target)
    probe = ClosureRecall(
        fast=0.0, false_accept=false_accept, false_reject=false_reject,
        write=write, store=store, scan=scan, extract=extract,
    )
    base = probe.write * probe.store * probe.extract
    if base <= 0.0:
        raise ValueError("target unreachable: write*store*extract is zero")
    needed_bracket = target / base
    at_zero = ClosureRecall(0.0, false_accept, false_reject, write, store, scan, extract).bracket
    at_one = ClosureRecall(1.0, false_accept, false_reject, write, store, scan, extract).bracket
    if needed_bracket > max(at_zero, at_one):
        raise ValueError(
            f"target {target} unreachable: needs bracket {needed_bracket:.6g}, "
            f"max attainable is {max(at_zero, at_one):.6g}"
        )
    if at_zero >= needed_bracket:
        return 0.0
    slope = at_one - at_zero
    if slope <= 0.0:  # covered by the check above, kept for clarity
        raise ValueError("target unreachable: recall does not increase with fast recall")
    return (needed_bracket - at_zero) / slope


def union_fast_recall(probes: Iterable[float]) -> float:
    """Recall of k independent fast probes: 1 - prod(1 - r_i).

    Independence is an assumption (e.g. dense + BM25 + sketch probes fail on
    different queries). Without it only the Fréchet bounds hold:
    max(r_i) <= r_union <= min(1, sum(r_i)).
    """
    miss = 1.0
    for i, p in enumerate(probes):
        miss *= 1.0 - _check_probability(f"probes[{i}]", p)
    return 1.0 - miss
