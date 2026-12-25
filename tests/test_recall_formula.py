import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.eval.recall_formula import (  # noqa: E402
    ClosureRecall,
    required_fast_recall,
    union_fast_recall,
)


class TestClosureRecall(unittest.TestCase):
    def test_theorem_any_fast_recall(self):
        for fast in (0.0, 0.25, 0.5, 0.9, 1.0):
            for false_reject in (0.0, 0.3):
                query = ClosureRecall(fast=fast, false_reject=false_reject)
                self.assertEqual(query.recall(), 1.0)
                self.assertTrue(query.is_exact())

    def test_no_fallback_reduces_to_fast_path(self):
        for fast in (0.0, 0.4, 1.0):
            query = ClosureRecall(fast=fast, scan=0.0)
            self.assertAlmostEqual(query.recall(), fast)

    def test_worked_examples(self):
        cases = [
            (ClosureRecall(fast=0.9), 1.0, 0.1),
            (ClosureRecall(fast=0.5), 1.0, 0.5),
            (
                ClosureRecall(fast=0.9, false_accept=0.05, false_reject=0.02),
                0.995,
                0.113,
            ),
            (ClosureRecall(fast=0.8), 1.0, 0.2),
            (
                ClosureRecall(
                    fast=0.95, false_accept=0.2, false_reject=0.1, extract=0.96
                ),
                0.9504,
                0.135,
            ),
        ]
        for query, expected_recall, expected_tau in cases:
            self.assertAlmostEqual(query.recall(), expected_recall, places=10)
            self.assertAlmostEqual(query.fallback_rate, expected_tau, places=10)

    def test_false_accept_is_the_only_loss_with_complete_scan(self):
        query = ClosureRecall(fast=0.5, false_accept=0.2)
        self.assertAlmostEqual(query.recall(), 0.9)

    def test_monotone_in_fast_recall_with_complete_scan(self):
        values = [
            ClosureRecall(fast=r, false_accept=0.1).recall()
            for r in (0.0, 0.3, 0.6, 1.0)
        ]
        self.assertEqual(values, sorted(values))

    def test_latency(self):
        query = ClosureRecall(fast=0.5)
        self.assertAlmostEqual(query.expected_latency(2.0, 10.0), 7.0)
        with self.assertRaises(ValueError):
            query.expected_latency(-1.0, 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ClosureRecall(fast=1.5)
        with self.assertRaises(ValueError):
            ClosureRecall(fast=0.5, extract=-0.1)


class TestRequiredFastRecall(unittest.TestCase):
    def test_inverts_recall(self):
        params = dict(false_accept=0.05, false_reject=0.02)
        # at_zero = (1 - a) * F = 0.95, so only targets above it pin r > 0.
        for target in (0.96, 0.99, 0.995):
            fast = required_fast_recall(target, **params)
            self.assertAlmostEqual(
                ClosureRecall(fast=fast, **params).recall(), target, places=12
            )

    def test_zero_when_reachable_at_zero(self):
        self.assertEqual(required_fast_recall(0.0, false_accept=0.1), 0.0)

    def test_unreachable_target(self):
        with self.assertRaises(ValueError):
            required_fast_recall(1.0, extract=0.5)

    def test_target_validation(self):
        with self.assertRaises(ValueError):
            required_fast_recall(2.0)


class TestUnion(unittest.TestCase):
    def test_union(self):
        self.assertAlmostEqual(union_fast_recall([0.5, 0.5]), 0.75)
        self.assertEqual(union_fast_recall([]), 0.0)
        self.assertEqual(union_fast_recall([1.0, 0.0]), 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            union_fast_recall([0.5, 1.5])


if __name__ == "__main__":
    unittest.main()
