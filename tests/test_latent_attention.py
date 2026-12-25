import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.attention import LatentKVCache
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.memory import MemoryState

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestLatentAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = preset_tiny(kv_latent_dim=8)
        self.model = MemLedgerLM(self.cfg).eval()

    def test_forward_and_cache_shape(self):
        x = torch.randint(0, self.cfg.vocab_size, (2, 6))
        out = self.model(x, use_cache=True)
        self.assertEqual(out.logits.shape, (2, 6, self.cfg.vocab_size))
        for layer in out.past_key_values.layers:
            self.assertIsInstance(layer, LatentKVCache)
            self.assertEqual(layer.c.shape, (2, 6, 8))
            self.assertEqual(layer.length, 6)

    def test_incremental_matches_full(self):
        x = torch.randint(0, self.cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = self.model(x).logits
            past = None
            last = None
            for i in range(x.shape[1]):
                out = self.model(x[:, i : i + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = out.logits
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)

    def test_budget_caps_latent_cache(self):
        cfg = preset_tiny(kv_latent_dim=8, cache_budget=5, cache_window=2)
        model = MemLedgerLM(cfg).eval()
        past = None
        for _ in range(12):
            out = model(
                torch.randint(0, cfg.vocab_size, (1, 1)),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            for layer in past.layers:
                self.assertLessEqual(layer.length, 5)
        self.assertEqual(past.length, 12)

    def test_memory_prefix_is_not_cached(self):
        memory = MemoryState(torch.randn(2, 3, self.cfg.d_model))
        x = torch.randint(0, self.cfg.vocab_size, (2, 6))
        out = self.model(x, memory=memory, use_cache=True)
        for layer in out.past_key_values.layers:
            self.assertEqual(layer.length, 6)

    def test_latent_cache_is_smaller_than_materialized(self):
        gqa = MemLedgerLM(preset_tiny()).eval()
        x = torch.randint(0, 256, (1, 4))
        with torch.no_grad():
            gqa_past = gqa(x, use_cache=True).past_key_values
            mla_past = self.model(x, use_cache=True).past_key_values
        gqa_elements = sum(layer.k.numel() + layer.v.numel() for layer in gqa_past.layers)
        mla_elements = sum(layer.c.numel() for layer in mla_past.layers)
        self.assertLess(mla_elements, gqa_elements)


if __name__ == "__main__":
    unittest.main()
