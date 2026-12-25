import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.quantization import QuantizedTensor

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestQuantizedTensor(unittest.TestCase):
    def test_roundtrip_shape_and_error(self):
        torch.manual_seed(0)
        x = torch.randn(2, 3, 16)
        for bits in (8, 4, 2):
            qt = QuantizedTensor.quantize(x, bits)
            self.assertEqual(qt.shape, x.shape)
            error = (qt.dequantize() - x).abs().max().item()
            qmax = 2 ** (bits - 1) - 1
            bound = (x.abs().amax(dim=-1) / qmax).max().item()
            self.assertLessEqual(error, bound + 1e-6)
            self.assertLess(qt.nbytes, x.numel() * x.element_size())

    def test_packing_shapes(self):
        x = torch.randn(2, 5, 8)
        self.assertEqual(QuantizedTensor.quantize(x, 4).data.shape, (2, 5, 4))
        self.assertEqual(QuantizedTensor.quantize(x, 2).data.shape, (2, 5, 2))
        self.assertEqual(QuantizedTensor.quantize(x, 8).data.shape, (2, 5, 8))

    def test_rejects_bad_last_dim(self):
        with self.assertRaises(ValueError):
            QuantizedTensor.quantize(torch.randn(2, 3, 15), 4)

    def test_index_select_and_cat(self):
        torch.manual_seed(0)
        a = QuantizedTensor.quantize(torch.randn(2, 4, 8), 4)
        b = QuantizedTensor.quantize(torch.randn(2, 4, 8), 4)
        joined = a.cat(b, dim=1)
        self.assertEqual(joined.shape, (2, 8, 8))
        selected = joined.index_select(1, torch.tensor([0, 7]))
        self.assertEqual(selected.shape, (2, 2, 8))
        with self.assertRaises(ValueError):
            a.index_select(2, torch.tensor([0]))

    def test_dequantize_dtype(self):
        qt = QuantizedTensor.quantize(torch.randn(2, 3, 4), 8)
        self.assertEqual(qt.dequantize(torch.float16).dtype, torch.float16)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestQuantizedCache(unittest.TestCase):
    def _incremental(self, model, x):
        past = None
        last = None
        for i in range(x.shape[1]):
            out = model(x[:, i : i + 1], past_key_values=past, use_cache=True)
            past = out.past_key_values
            last = out.logits
        return last

    def test_gqa_incremental_matches_full_quantized(self):
        torch.manual_seed(0)
        cfg = preset_tiny(kv_bits=4)
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = model(x, use_cache=True).logits
            last = self._incremental(model, x)
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)

    def test_latent_incremental_matches_full_quantized(self):
        torch.manual_seed(0)
        cfg = preset_tiny(kv_latent_dim=8, kv_bits=4)
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            full = model(x, use_cache=True).logits
            last = self._incremental(model, x)
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)

    def test_quantized_cache_uses_fewer_bytes(self):
        torch.manual_seed(0)
        x = torch.randint(0, 256, (1, 6))
        with torch.no_grad():
            fp = MemLedgerLM(preset_tiny(kv_latent_dim=8)).eval()(x, use_cache=True)
            q4 = MemLedgerLM(preset_tiny(kv_latent_dim=8, kv_bits=4)).eval()(x, use_cache=True)
        fp_bytes = sum(layer.nbytes for layer in fp.past_key_values.layers)
        q4_bytes = sum(layer.nbytes for layer in q4.past_key_values.layers)
        self.assertLess(q4_bytes, fp_bytes)

    def test_budget_with_quantization(self):
        torch.manual_seed(0)
        cfg = preset_tiny(kv_latent_dim=8, kv_bits=4, cache_budget=5, cache_window=2)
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


if __name__ == "__main__":
    unittest.main()
