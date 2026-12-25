import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.tokenizer import ByteTokenizer  # noqa: E402

try:
    from memledger.data.niah import NiahDataset, collate_niah

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


class TestByteTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        tokenizer = ByteTokenizer()
        text = "hello svc-abc123 (auth) = tok-9f8e7d6c\n"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_vocab(self):
        tokenizer = ByteTokenizer()
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertEqual(tokenizer.pad_id, 0)
        self.assertEqual(len(tokenizer.encode("é")), 2)  # utf-8


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestNiahDataset(unittest.TestCase):
    def setUp(self):
        self.dataset = NiahDataset(
            n_samples=3, n_sentences=16, n_needles=4, max_len=2048
        )

    def test_item_is_masked_prompt_plus_answer(self):
        item = self.dataset[0]
        self.assertEqual(item.input_ids.shape, item.targets.shape)
        prompt_len = len(item.prompt_ids)
        self.assertTrue((item.targets[: prompt_len - 1] == -100).all())
        answer_ids = item.targets[prompt_len - 1 : -1]
        self.assertTrue((answer_ids != -100).all())
        self.assertEqual(item.targets[-1], -100)
        decoded = self.dataset.tokenizer.decode(answer_ids.tolist()).strip()
        self.assertEqual(decoded, item.answer)

    def test_targets_are_next_token_aligned(self):
        item = self.dataset[0]
        positions = (item.targets != -100).nonzero(as_tuple=False).squeeze(1)
        self.assertGreater(len(positions), 0)
        for i in positions.tolist():
            self.assertEqual(int(item.targets[i]), int(item.input_ids[i + 1]))

    def test_collate_pads_right(self):
        batch = collate_niah([self.dataset[0], self.dataset[1]])
        self.assertEqual(batch["input_ids"].shape, batch["targets"].shape)
        self.assertEqual(batch["input_ids"].shape[0], 2)

    def test_bad_max_len_raises(self):
        with self.assertRaises(RuntimeError):
            NiahDataset(n_samples=1, n_sentences=64, max_len=8)[0]

    def test_value_digits_flow_through(self):
        dataset = NiahDataset(
            n_samples=1, n_sentences=8, n_needles=2, max_len=2048, value_digits=2
        )
        self.assertRegex(dataset[0].answer, r"^tok-[0-9a-f]{2}$")


if __name__ == "__main__":
    unittest.main()
