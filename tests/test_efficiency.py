import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.eval.efficiency import (  # noqa: E402
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    MemoryBudget,
    ModelSpec,
    human_bytes,
    inference_footprint,
    kv_cache_bytes,
)
from memledger.models.config import preset_50m  # noqa: E402

TOKENS_4M = 4 * 1024 * 1024


class TestModelSpec(unittest.TestCase):
    def test_kv_bytes_per_token(self):
        spec = ModelSpec("toy", n_layers=24, n_kv_heads=4, head_dim=128)
        # 2 (K,V) * 24 layers * 4 heads * 128 dim * 2 bytes
        self.assertEqual(spec.kv_bytes_per_token(), 49_152)

    def test_kv_bytes_scales_with_tokens(self):
        spec = ModelSpec("toy", n_layers=24, n_kv_heads=4, head_dim=128)
        self.assertEqual(spec.kv_bytes(1000), 1000 * 49_152)

    def test_quantized_kv_is_fraction_of_fp16(self):
        spec = ModelSpec("toy", n_layers=24, n_kv_heads=4, head_dim=128)
        self.assertEqual(kv_cache_bytes(spec, 1000, bits=16), spec.kv_bytes(1000))
        self.assertEqual(kv_cache_bytes(spec, 1000, bits=2), spec.kv_bytes(1000) // 8)

    def test_rejects_bad_geometry(self):
        with self.assertRaises(ValueError):
            ModelSpec("bad", n_layers=0, n_kv_heads=4, head_dim=128)
        with self.assertRaises(ValueError):
            ModelSpec("bad", n_layers=24, n_kv_heads=4, head_dim=128).kv_bytes(-1)
        with self.assertRaises(ValueError):
            kv_cache_bytes(
                ModelSpec("toy", n_layers=24, n_kv_heads=4, head_dim=128), 10, bits=0
            )


class TestMemoryBudget(unittest.TestCase):
    def test_total_and_components(self):
        budget = MemoryBudget().add("sparse_kv", 42 * BYTES_PER_MIB).add("state", 10 * BYTES_PER_MIB)
        budget.add("sparse_kv", 2 * BYTES_PER_MIB)
        self.assertEqual(budget.components["sparse_kv"], 44 * BYTES_PER_MIB)
        self.assertEqual(budget.total, 54 * BYTES_PER_MIB)

    def test_headline_ratio_at_7_mib(self):
        budget = MemoryBudget().add("resident", 7 * BYTES_PER_MIB)
        self.assertAlmostEqual(budget.compression_ratio(112 * BYTES_PER_GIB), 16_384.0)

    def test_bytes_per_token_at_4m(self):
        budget = MemoryBudget().add("resident", 68 * BYTES_PER_MIB)
        self.assertAlmostEqual(budget.bytes_per_token(TOKENS_4M), 17.0)

    def test_empty_budget_has_no_ratio(self):
        with self.assertRaises(ZeroDivisionError):
            MemoryBudget().compression_ratio(1)

    def test_rejects_negative_and_zero_tokens(self):
        with self.assertRaises(ValueError):
            MemoryBudget().add("x", -1)
        with self.assertRaises(ValueError):
            MemoryBudget().add("x", 1).bytes_per_token(0)


class TestInferenceFootprint(unittest.TestCase):
    def _big_config(self):
        return preset_50m(
            d_model=2048, n_layers=24, n_heads=16, n_kv_heads=4, head_dim=128
        )

    def test_50m_fits_900mb(self):
        budget = inference_footprint(
            preset_50m(),
            kv_cache_bytes=68 * BYTES_PER_MIB,
            ledger_bytes=40 * BYTES_PER_MIB,
            sketch_bytes=20 * BYTES_PER_MIB,
        )
        self.assertLess(budget.total, 900 * 10**6)
        self.assertIn("weights", budget.components)

    def test_1_5b_fp16_does_not_fit(self):
        cfg = self._big_config()
        self.assertGreater(cfg.parameter_count(), 1_400_000_000)
        budget = inference_footprint(
            cfg,
            kv_cache_bytes=68 * BYTES_PER_MIB,
            ledger_bytes=40 * BYTES_PER_MIB,
            sketch_bytes=20 * BYTES_PER_MIB,
        )
        self.assertGreater(budget.total, 900 * 10**6)

    def test_1_5b_4bit_with_tight_cache_fits(self):
        budget = inference_footprint(
            self._big_config(),
            kv_cache_bytes=10 * BYTES_PER_MIB,
            ledger_bytes=20 * BYTES_PER_MIB,
            sketch_bytes=10 * BYTES_PER_MIB,
            weight_bits=4,
        )
        self.assertLess(budget.total, 900 * 10**6)

    def test_rejects_bad_weight_bits(self):
        with self.assertRaises(ValueError):
            inference_footprint(preset_50m(), weight_bits=0)


class TestHumanBytes(unittest.TestCase):
    def test_units(self):
        self.assertEqual(human_bytes(512), "512 B")
        self.assertEqual(human_bytes(7 * BYTES_PER_MIB), "7.00 MiB")
        self.assertEqual(human_bytes(112 * BYTES_PER_GIB), "112.00 GiB")
        self.assertEqual(human_bytes(-2 * BYTES_PER_MIB), "-2.00 MiB")


if __name__ == "__main__":
    unittest.main()
