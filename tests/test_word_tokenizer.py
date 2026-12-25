import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.generators.niah_id import generate_niah_id  # noqa: E402
from memledger.data.niah import build_tokenizer, synthetic_corpus  # noqa: E402
from memledger.data.word_tokenizer import WordTokenizer  # noqa: E402


class TestWordTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = WordTokenizer.fit(synthetic_corpus(1, 1, 2))

    def test_roundtrip_on_held_out_text(self):
        for seed in (10_000, 10_001, 10_002):
            sample = generate_niah_id(
                seed=seed, n_sentences=1, n_needles=1, value_digits=2
            )
            text = (
                f"{sample.prompt}\n\nQuestion: {sample.question}\n"
                f"Answer: {sample.answer}"
            )
            self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_identifier_is_split(self):
        pieces = [
            self.tokenizer.tokens[i] for i in self.tokenizer.encode("svc-c2094c")
        ]
        self.assertIn("svc", pieces)
        self.assertNotIn("svc-c2094c", pieces)
        self.assertIn("c", pieces)
        self.assertIn("2", pieces)

    def test_whitespace_is_lossless(self):
        text = "a  b\n\nc\t"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_pad_id(self):
        self.assertEqual(self.tokenizer.pad_id, 0)
        self.assertEqual(self.tokenizer.tokens[0], "<pad>")

    def test_build_tokenizer(self):
        self.assertEqual(build_tokenizer("byte").vocab_size, 256)
        self.assertGreater(build_tokenizer("word", 1, 1, 2).vocab_size, 1)
        with self.assertRaises(ValueError):
            build_tokenizer("nope")


if __name__ == "__main__":
    unittest.main()
