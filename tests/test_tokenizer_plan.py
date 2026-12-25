import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.tokenizer_plan import (  # noqa: E402
    REAL_MODEL_TOKENIZER,
    REAL_MODEL_VOCAB_SIZE,
    TOKENIZER_DECISION,
    TOKENIZER_SAMPLE_TOKENS,
    EmbeddingCost,
    embedding_cost,
    embedding_cost_table,
)
from memledger.models.config import preset_1_5b, preset_50m  # noqa: E402


class TestTokenizerDecision(unittest.TestCase):
    def test_decision_matches_target_preset(self):
        cfg = preset_1_5b()
        self.assertEqual(REAL_MODEL_VOCAB_SIZE, 65_536)
        self.assertEqual(cfg.vocab_size, REAL_MODEL_VOCAB_SIZE)
        self.assertEqual(REAL_MODEL_TOKENIZER, "byte-level-bpe")
        self.assertEqual(TOKENIZER_DECISION, "train-64k-byte-level-bpe")
        self.assertEqual(TOKENIZER_SAMPLE_TOKENS, 10_000_000_000)
        self.assertEqual(preset_50m().vocab_size, REAL_MODEL_VOCAB_SIZE)

    def test_64k_embedding_cost_on_target(self):
        cfg = preset_1_5b()
        cost = embedding_cost(65_536, 2048)
        self.assertIsInstance(cost, EmbeddingCost)
        self.assertEqual(cost.parameter_count, 134_217_728)
        self.assertEqual(cost.nbytes, 268_435_456)  # 256 MiB at fp16
        self.assertAlmostEqual(cost.share_of(cfg.parameter_count()), 0.0859, places=3)
        cost_50m = embedding_cost(65_536, preset_50m().d_model)
        self.assertEqual(cost_50m.parameter_count, 33_554_432)
        self.assertEqual(cost_50m.nbytes, 67_108_864)  # 64 MiB at fp16
        self.assertEqual(preset_50m().parameter_count(), 79_180_288)

    def test_untied_and_low_precision_costs(self):
        tied = embedding_cost(65_536, 2048)
        untied = embedding_cost(65_536, 2048, tied=False)
        self.assertEqual(untied.parameter_count, 2 * tied.parameter_count)
        low = embedding_cost(65_536, 2048, weight_bits=4.0)
        self.assertEqual(low.nbytes, tied.nbytes // 4)

    def test_comparison_table_includes_default_64k(self):
        table = embedding_cost_table(2048)
        self.assertEqual(
            [row.vocab_size for row in table],
            [8192, 16_384, 32_768, 65_536, 131_072],
        )
        by_vocab = {row.vocab_size: row for row in table}
        self.assertEqual(
            by_vocab[131_072].parameter_count, 2 * by_vocab[65_536].parameter_count
        )

    def test_validation(self):
        with self.assertRaises(ValueError):
            embedding_cost(0, 2048)
        with self.assertRaises(ValueError):
            embedding_cost(65_536, 0)
        with self.assertRaises(ValueError):
            embedding_cost(65_536, 2048, weight_bits=0)
        with self.assertRaises(ValueError):
            EmbeddingCost(65_536, 2048, tied="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            embedding_cost(65_536, 2048).share_of(0)
        with self.assertRaises(ValueError):
            embedding_cost_table(2048, ())


if __name__ == "__main__":
    unittest.main()
