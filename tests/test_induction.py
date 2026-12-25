import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from memledger.data.induction import InductionDataset

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestInductionDataset(unittest.TestCase):
    def setUp(self):
        self.dataset = InductionDataset(
            n_samples=4, length=16, vocab=4, max_len=128
        )

    def test_deterministic(self):
        self.assertEqual(self.dataset[0].input_ids.tolist(), self.dataset[0].input_ids.tolist())

    def test_query_matches_earlier_occurrence(self):
        item = self.dataset[0]
        prompt = self.dataset.tokenizer.decode(item.prompt_ids.tolist())
        letters = prompt.removesuffix(" ->").split()
        query = letters[-1]
        position = letters.index(query)
        self.assertLess(position, len(letters) - 1)
        self.assertEqual(letters[position + 1], item.answer)

    def test_targets_are_next_token_aligned(self):
        item = self.dataset[0]
        positions = (item.targets != -100).nonzero(as_tuple=False).squeeze(1)
        self.assertGreater(len(positions), 0)
        for i in positions.tolist():
            self.assertEqual(int(item.targets[i]), int(item.input_ids[i + 1]))

    def test_validation(self):
        with self.assertRaises(ValueError):
            InductionDataset(vocab=1)
        with self.assertRaises(ValueError):
            InductionDataset(length=1)
        with self.assertRaises(ValueError):
            InductionDataset(n_samples=0)


if __name__ == "__main__":
    unittest.main()
