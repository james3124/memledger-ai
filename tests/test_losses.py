import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.train.losses import (
        budget_regularizer,
        distillation_kl,
        memory_objective,
        retrieval_infonce,
        routing_cross_entropy,
        state_consistency_loss,
    )

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestMemoryLosses(unittest.TestCase):
    def test_distillation_kl_zero_when_equal_and_grad(self):
        teacher = torch.randn(2, 3, 5)
        same = distillation_kl(teacher, teacher.clone())
        self.assertAlmostEqual(float(same), 0.0, places=6)
        student = torch.randn(2, 3, 5, requires_grad=True)
        loss = distillation_kl(student, teacher, temperature=2.0)
        loss.backward()
        self.assertIsNotNone(student.grad)
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            distillation_kl(student, torch.randn(2, 3, 4))

    def test_retrieval_infonce(self):
        q = torch.randn(4, 8, requires_grad=True)
        p = torch.randn(4, 8)
        n = torch.randn(4, 3, 8)
        loss = retrieval_infonce(q, p, n, temperature=0.1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(q.grad)
        aligned = retrieval_infonce(q, q, -q[:, None, :].expand(4, 2, 8), temperature=0.1)
        random = retrieval_infonce(q.detach(), p, n, temperature=0.1)
        self.assertLess(float(aligned.detach()), float(random.detach()) + 5.0)
        with self.assertRaises(ValueError):
            retrieval_infonce(q, p, torch.randn(4, 3, 7))

    def test_routing_state_and_budget_terms(self):
        logits = torch.randn(3, 5, requires_grad=True)
        labels = torch.tensor([0, 2, 4])
        route = routing_cross_entropy(logits, labels)
        self.assertTrue(torch.isfinite(route))
        route.backward()
        with self.assertRaises(ValueError):
            routing_cross_entropy(logits, torch.tensor([0, 1]))

        pred_tokens = torch.randn(2, 3, 4, requires_grad=True)
        targets = torch.tensor([[1, 2, -100], [0, 3, 1]])
        ce = state_consistency_loss(pred_tokens, targets)
        self.assertTrue(torch.isfinite(ce))
        pred_state = torch.randn(2, 3)
        mse = state_consistency_loss(pred_state, torch.zeros(2, 3))
        self.assertAlmostEqual(float(mse), float(pred_state.square().mean()))

        self.assertEqual(float(budget_regularizer(5, 10)), 0.0)
        self.assertAlmostEqual(float(budget_regularizer(15, 10)), 25.0)
        self.assertAlmostEqual(float(budget_regularizer(10, 10)), 0.0)

    def test_memory_objective_combines_terms(self):
        lm = torch.tensor(1.0)
        extra = torch.tensor(2.0)
        total = memory_objective(
            lm,
            kl_loss=extra,
            retrieval_loss=extra,
            routing_loss=extra,
            state_loss=extra,
            budget_loss=extra,
            lambda_kl=0.1,
            lambda_retrieval=0.2,
            lambda_routing=0.3,
            lambda_state=0.4,
            lambda_budget=0.5,
        )
        self.assertAlmostEqual(float(total), 1.0 + 2.0 * 1.5)
        with self.assertRaises(ValueError):
            memory_objective(lm, lambda_kl=0.1)
        with self.assertRaises(ValueError):
            memory_objective(lm, kl_loss=extra, lambda_kl=-0.1)


if __name__ == "__main__":
    unittest.main()
