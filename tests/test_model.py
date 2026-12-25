import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.models.config import (  # noqa: E402
    ModelConfig,
    preset_50m,
    preset_50m_hybrid,
    preset_50m_mla,
    preset_tiny,
)

try:
    import torch

    from memledger.models.hybrid import MemLedgerLM, count_parameters

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only without torch
    HAS_TORCH = False


class TestModelConfig(unittest.TestCase):
    def test_preset_50m_geometry(self):
        cfg = preset_50m()
        self.assertEqual(cfg.d_model, cfg.n_heads * cfg.head_dim)
        self.assertEqual(cfg.n_heads % cfg.n_kv_heads, 0)
        self.assertEqual(cfg.d_ff, 2048)
        self.assertEqual(cfg.vocab_size, 65_536)
        self.assertEqual(cfg.parameter_count(), 79_180_288)

    def test_rejects_bad_geometry(self):
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_heads=8, head_dim=64)
        with self.assertRaises(ValueError):
            ModelConfig(n_heads=8, n_kv_heads=3)
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=0)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestMemLedgerLM(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = preset_tiny()
        self.model = MemLedgerLM(self.cfg)

    def test_parameter_count_of_50m_preset(self):
        model = MemLedgerLM(preset_50m())
        n = count_parameters(model)
        self.assertGreater(n, 78_000_000)
        self.assertLess(n, 80_000_000)

    def test_hybrid_preset_is_50m_class(self):
        model = MemLedgerLM(preset_50m_hybrid())
        n = count_parameters(model)
        self.assertGreater(n, 79_000_000)
        self.assertLess(n, 81_000_000)

    def test_mla_preset_is_50m_class(self):
        model = MemLedgerLM(preset_50m_mla())
        n = count_parameters(model)
        self.assertGreater(n, 77_500_000)
        self.assertLess(n, 79_000_000)

    def test_closed_form_matches_module_count(self):
        for cfg in (preset_50m(), preset_50m_hybrid(), preset_50m_mla(), preset_tiny()):
            self.assertEqual(cfg.parameter_count(), count_parameters(MemLedgerLM(cfg)))

    def test_forward_shapes_and_loss(self):
        x = torch.randint(0, self.cfg.vocab_size, (2, 16))
        y = torch.randint(0, self.cfg.vocab_size, (2, 16))
        out = self.model(x, targets=y)
        self.assertEqual(out.logits.shape, (2, 16, self.cfg.vocab_size))
        self.assertIsNotNone(out.loss)
        self.assertTrue(torch.isfinite(out.loss))
        self.assertIsNone(out.past_key_values)

    def test_causality(self):
        self.model.eval()
        x = torch.randint(0, self.cfg.vocab_size, (1, 8))
        x2 = x.clone()
        x2[0, 5:] = (x2[0, 5:] + 1) % self.cfg.vocab_size
        with torch.no_grad():
            a = self.model(x).logits
            b = self.model(x2).logits
        torch.testing.assert_close(a[:, :5], b[:, :5])

    def test_incremental_cache_matches_full_forward(self):
        self.model.eval()
        x = torch.randint(0, self.cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = self.model(x).logits
            past = None
            last = None
            for i in range(x.shape[1]):
                out = self.model(
                    x[:, i : i + 1], past_key_values=past, use_cache=True
                )
                past = out.past_key_values
                last = out.logits
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)

    def test_rejects_too_long_sequence(self):
        x = torch.randint(0, self.cfg.vocab_size, (1, self.cfg.max_seq_len + 1))
        with self.assertRaises(ValueError):
            self.model(x)


if __name__ == "__main__":
    unittest.main()
