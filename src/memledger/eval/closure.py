"""Measure the Verbatim-Closure Recall factors end to end.

The fast path answers from the prompt alone. The verifier independently
re-resolves the identifier in the exact ledger and checks the proposed answer.
On rejection the fallback copies the ledger value. The resulting counts estimate
``r, a, b, F, X`` and are composed with ``recall_formula.ClosureRecall``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .recall_formula import ClosureRecall


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@dataclass(frozen=True)
class ClosureReport:
    n: int
    stored: int
    fast_correct: int
    fast_wrong: int
    accepted: int
    rejected: int
    false_accept: int
    false_reject: int
    fallback_success: int
    final_correct: int

    @property
    def store(self) -> float:
        return _ratio(self.stored, self.n)

    @property
    def fast_recall(self) -> float:
        return _ratio(self.fast_correct, self.stored)

    @property
    def false_accept_rate(self) -> float:
        return _ratio(self.false_accept, self.fast_wrong)

    @property
    def false_reject_rate(self) -> float:
        return _ratio(self.false_reject, self.fast_correct)

    @property
    def fallback_rate(self) -> float:
        return _ratio(self.rejected, self.stored)

    @property
    def scan_rate(self) -> float:
        return 1.0 if self.rejected == 0 else self.fallback_success / self.rejected

    @property
    def evidence_found(self) -> int:
        return (self.accepted - self.false_accept) + self.fallback_success

    @property
    def extract_rate(self) -> float:
        return _ratio(self.final_correct, self.evidence_found)

    @property
    def empirical_recall(self) -> float:
        return _ratio(self.final_correct, self.n)

    @property
    def closure(self) -> ClosureRecall:
        return ClosureRecall(
            fast=self.fast_recall,
            false_accept=self.false_accept_rate,
            false_reject=self.false_reject_rate,
            write=1.0,
            store=self.store,
            scan=self.scan_rate,
            extract=self.extract_rate,
        )

    @property
    def predicted_recall(self) -> float:
        return self.closure.recall()

    def summary(self) -> str:
        return (
            f"n={self.n}  stored={self.stored}  fast_correct={self.fast_correct}  "
            f"rejected={self.rejected}\n"
            f"  r(fast recall)={self.fast_recall:.4f}  "
            f"a(false accept)={self.false_accept_rate:.4f}  "
            f"b(false reject)={self.false_reject_rate:.4f}\n"
            f"  S(store)={self.store:.4f}  F(scan)={self.scan_rate:.4f}  "
            f"X(extract)={self.extract_rate:.4f}  tau(fallback)={self.fallback_rate:.4f}\n"
            f"  predicted VCR={self.predicted_recall:.4f}  "
            f"empirical recall={self.empirical_recall:.4f}"
        )


def measure_closure(
    fast: Sequence[str],
    expected: Sequence[str | None],
    verifier: Callable[[str, str], bool] | None = None,
    scan: Callable[[int], bool] | None = None,
) -> ClosureReport:
    """Compose one fast answer per query with a verifier and a fallback.

    ``expected[i]`` is None when the evidence was not stored (S < 1).
    ``verifier`` defaults to exact string equality after stripping.
    ``scan`` says whether the fallback finds the evidence for query i.
    """
    if len(fast) != len(expected):
        raise ValueError("fast and expected must have the same length")
    if verifier is None:
        verifier = lambda answer, target: answer.strip() == target.strip()  # noqa: E731
    if scan is None:
        scan = lambda i: True  # noqa: E731

    counts = dict(
        stored=0,
        fast_correct=0,
        fast_wrong=0,
        accepted=0,
        rejected=0,
        false_accept=0,
        false_reject=0,
        fallback_success=0,
        final_correct=0,
    )

    for i, (proposal, target) in enumerate(zip(fast, expected)):
        if target is None:
            continue
        counts["stored"] += 1
        correct = proposal.strip() == target.strip()
        accepted = verifier(proposal, target)

        if correct:
            counts["fast_correct"] += 1
        else:
            counts["fast_wrong"] += 1

        if accepted:
            counts["accepted"] += 1
            if correct:
                counts["final_correct"] += 1
            else:
                counts["false_accept"] += 1
        else:
            counts["rejected"] += 1
            if correct:
                counts["false_reject"] += 1
            if scan(i):
                counts["fallback_success"] += 1
                counts["final_correct"] += 1

    return ClosureReport(n=len(expected), **counts)
