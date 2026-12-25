import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.train.optim import RAdam

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestRAdam(unittest.TestCase):
    def test_converges_on_quadratic(self):
        torch.manual_seed(0)
        target = torch.tensor([1.0, -2.0, 0.5])
        x = torch.zeros(3, requires_grad=True)
        opt = RAdam([x], lr=0.05)
        for _ in range(500):
            opt.zero_grad()
            loss = ((x - target) ** 2).sum()
            loss.backward()
            opt.step()
        self.assertLess((x - target).abs().max().item(), 0.05)

    def test_state_tracks_steps(self):
        x = torch.zeros(2, requires_grad=True)
        opt = RAdam([x], lr=0.01)
        (x.sum()).backward()
        opt.step()
        state = opt.state[x]
        self.assertEqual(state["step"], 1)
        self.assertEqual(state["exp_avg"].shape, x.shape)
        self.assertEqual(state["exp_avg_sq"].shape, x.shape)

    def test_rejects_sparse_gradients(self):
        p = torch.nn.Parameter(torch.zeros(2, 4))
        indices = torch.tensor([[0, 1], [1, 2]])
        values = torch.tensor([1.0, 2.0])
        with torch.sparse.check_sparse_tensor_invariants():
            p.grad = torch.sparse_coo_tensor(indices, values, (2, 4))
        opt = RAdam([p], lr=0.01)
        with self.assertRaises(RuntimeError):
            opt.step()

    def test_validation(self):
        x = torch.zeros(2, requires_grad=True)
        with self.assertRaises(ValueError):
            RAdam([x], lr=-1)
        with self.assertRaises(ValueError):
            RAdam([x], betas=(0.9, 1.0))


if __name__ == "__main__":
    unittest.main()
