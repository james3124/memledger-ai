import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.memory import MemoryState

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestMemoryState(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            MemoryState(torch.randn(2, 3))
        with self.assertRaises(ValueError):
            MemoryState(torch.randn(2, 3, 4), mask=torch.ones(2, 2))
        with self.assertRaises(ValueError):
            MemoryState(torch.randn(2, 3, 4), sources=("ledger",))

    def test_sources(self):
        memory = MemoryState(
            torch.randn(2, 3, 4), sources=("ledger", "sketch", "state")
        )
        self.assertEqual(memory.sources, ("ledger", "sketch", "state"))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestMemoryRead(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = preset_tiny()
        self.model = MemLedgerLM(self.cfg).eval()
        self.x = torch.randint(0, self.cfg.vocab_size, (2, 6))

    def test_masked_slots_do_not_matter(self):
        memory = torch.randn(2, 3, self.cfg.d_model)
        mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
        changed = memory.clone()
        changed[:, 2] = torch.randn(2, self.cfg.d_model)

        with torch.no_grad():
            a = self.model(self.x, memory=MemoryState(memory, mask)).logits
            b = self.model(self.x, memory=MemoryState(changed, mask)).logits
            c = self.model(self.x, memory=MemoryState(memory)).logits
            d = self.model(self.x, memory=MemoryState(changed)).logits

        torch.testing.assert_close(a, b)
        self.assertFalse(torch.allclose(c, d))

    def test_memory_receives_gradient(self):
        memory = torch.randn(2, 3, self.cfg.d_model, requires_grad=True)
        out = self.model(self.x, memory=MemoryState(memory))
        out.logits.sum().backward()
        self.assertIsNotNone(memory.grad)
        self.assertTrue(torch.isfinite(memory.grad).all())


if __name__ == "__main__":
    unittest.main()
