import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.attention import LayerKVCache
    from memledger.models.opmech import (
        ConsolidationScheduler,
        OrderGapStopper,
        decision_order_gap,
        kv_expand,
        kv_order_gap,
        kv_prune,
        order_gap,
    )

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestOrderGap(unittest.TestCase):
    def test_commuting_operators_have_zero_gap(self):
        gap, a, b = order_gap(
            2.0, 3.0, expand=lambda x, e: x + e, consolidate=lambda x: x + 1.0,
            metric=lambda x, y: abs(x - y),
        )
        self.assertEqual(gap, 0.0)
        self.assertEqual(a, b)

    def test_noncommuting_gap(self):
        gap, a, b = order_gap(
            2.0, 3.0, expand=lambda x, e: x + e, consolidate=lambda x: 0.5 * x,
            metric=lambda x, y: abs(x - y),
        )
        self.assertAlmostEqual(a, 2.5)  # Q(P(2)) = 0.5 * 5
        self.assertAlmostEqual(b, 4.0)  # P(Q(2)) = 1 + 3
        self.assertAlmostEqual(gap, 1.5)

    def test_decision_gap(self):
        gap = decision_order_gap(
            2.0, 3.0, expand=lambda x, e: x + e, consolidate=lambda x: 0.5 * x,
            decision=lambda x: x, metric=lambda x, y: abs(x - y),
        )
        self.assertAlmostEqual(gap, 1.5)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestControl(unittest.TestCase):
    def test_stopper_waits_for_window(self):
        stopper = OrderGapStopper(epsilon=0.1, window=3)
        self.assertFalse(stopper.update(0.05))
        self.assertFalse(stopper.update(0.05))
        self.assertTrue(stopper.update(0.05))

    def test_noisy_gap_does_not_settle(self):
        stopper = OrderGapStopper(epsilon=0.1, window=3)
        results = [stopper.update(g) for g in (0.5, 0.01, 0.5, 0.01, 0.5)]
        self.assertFalse(any(results))

    def test_stopper_reset(self):
        stopper = OrderGapStopper(epsilon=1.0, window=1)
        self.assertTrue(stopper.update(0.1))
        stopper.reset()
        self.assertEqual(len(stopper.history), 0)

    def test_stopper_validation(self):
        with self.assertRaises(ValueError):
            OrderGapStopper(epsilon=-0.1)
        with self.assertRaises(ValueError):
            OrderGapStopper(epsilon=0.1, window=0)

    def test_scheduler_triggers_at_cost(self):
        scheduler = ConsolidationScheduler(cost=1.0)
        self.assertFalse(scheduler.update(0.4))
        self.assertFalse(scheduler.update(0.4))
        self.assertTrue(scheduler.update(0.4))
        self.assertEqual(scheduler.accumulated, 0.0)

    def test_scheduler_validation(self):
        with self.assertRaises(ValueError):
            ConsolidationScheduler(cost=0.0)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestKVOrderGap(unittest.TestCase):
    def _cache(self, length=6, budget=4, window=2):
        torch.manual_seed(0)
        return LayerKVCache(
            k=torch.randn(1, 2, length, 4),
            v=torch.randn(1, 2, length, 4),
            score=torch.arange(length).float().unsqueeze(0),
            budget=budget,
            window=window,
        )

    def test_prune_respects_budget_and_keeps_recent(self):
        cache = self._cache()
        pruned = kv_prune(cache)
        self.assertEqual(pruned.length, 4)
        torch.testing.assert_close(pruned.k[..., -2:, :], cache.k[..., -2:, :])

    def test_prune_is_identity_within_budget(self):
        cache = self._cache(budget=10)
        self.assertIs(kv_prune(cache), cache)

    def test_expand(self):
        cache = self._cache()
        expanded = kv_expand(
            cache, torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4), torch.ones(1, 1)
        )
        self.assertEqual(expanded.length, 7)
        self.assertEqual(expanded.score.shape, (1, 7))

    def test_order_gap_is_zero_with_large_budget(self):
        cache = self._cache()
        gap, a, b = kv_order_gap(
            cache,
            torch.randn(1, 2, 1, 4),
            torch.randn(1, 2, 1, 4),
            torch.ones(1, 1),
            query=torch.randn(1, 2, 4),
            budget=100,
        )
        self.assertAlmostEqual(gap, 0.0, places=5)
        self.assertEqual(a.length, b.length)

    def test_order_gap_exposes_the_budget_difference(self):
        cache = self._cache()
        gap, a, b = kv_order_gap(
            cache,
            torch.randn(1, 2, 1, 4),
            torch.randn(1, 2, 1, 4),
            torch.ones(1, 1),
            query=torch.randn(1, 2, 4),
        )
        self.assertGreaterEqual(gap, 0.0)
        self.assertLessEqual(a.length, 4)  # expand then consolidate
        self.assertEqual(b.length, 5)  # consolidate then expand can exceed the budget


if __name__ == "__main__":
    unittest.main()
