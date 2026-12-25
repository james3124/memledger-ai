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
class TestAttentionMask(unittest.TestCase):
    def test_masked_key_does_not_affect_later_positions(self):
        torch.manual_seed(0)
        cfg = preset_tiny()
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 5))
        x2 = x.clone()
        x2[0, 2] = (x2[0, 2] + 1) % cfg.vocab_size
        mask = torch.tensor([[1, 1, 0, 1, 1]])

        with torch.no_grad():
            a = model(x, attention_mask=mask).logits
            b = model(x2, attention_mask=mask).logits
            c = model(x).logits
            d = model(x2).logits

        torch.testing.assert_close(a[:, 3:], b[:, 3:])
        self.assertFalse(torch.allclose(c[:, 3:], d[:, 3:]))

    def test_mask_shape_is_checked(self):
        cfg = preset_tiny()
        model = MemLedgerLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 5))
        with self.assertRaises(ValueError):
            model(x, attention_mask=torch.ones(2, 4))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestBoundedCache(unittest.TestCase):
    def test_budget_caps_each_layer(self):
        cfg = preset_tiny(cache_budget=6, cache_window=2)
        model = MemLedgerLM(cfg).eval()
        past = None
        for _ in range(15):
            out = model(
                torch.randint(0, cfg.vocab_size, (1, 1)),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            for layer in past.layers:
                self.assertLessEqual(layer.length, 6)
        self.assertEqual(past.length, 15)

    def test_memory_tokens_are_not_cached(self):
        cfg = preset_tiny()
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 7))
        memory = MemoryState(torch.randn(1, 3, cfg.d_model))
        out = model(x, memory=memory, use_cache=True)
        for layer in out.past_key_values.layers:
            self.assertEqual(layer.length, 7)


if __name__ == "__main__":
    unittest.main()
