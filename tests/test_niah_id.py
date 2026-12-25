import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.generators.niah_id import generate_niah_id  # noqa: E402


class TestNiahId(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(generate_niah_id(seed=7), generate_niah_id(seed=7))

    def test_seed_changes_sample(self):
        self.assertNotEqual(generate_niah_id(seed=7).prompt, generate_niah_id(seed=8).prompt)

    def test_needles_are_consistent(self):
        sample = generate_niah_id(seed=1, n_sentences=128, n_needles=5)
        self.assertEqual(len(sample.needles), 5)
        self.assertEqual(sample.length_sentences, 128)

        positions = [n.position for n in sample.needles]
        self.assertEqual(positions, sorted(set(positions)))

        ids = [n.needle_id for n in sample.needles]
        values = [n.value for n in sample.needles]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(values), len(set(values)))

        target = next(n for n in sample.needles if n.needle_id == sample.target_id)
        self.assertEqual(sample.answer, target.value)
        self.assertIn(sample.target_id, sample.question)

        for needle in sample.needles:
            self.assertIn(needle.value, sample.prompt)
            self.assertEqual(sample.prompt.count(needle.value), 1)

    def test_ask_selects_target(self):
        sample = generate_niah_id(seed=3, n_needles=4, ask=2)
        self.assertEqual(sample.target_id, sample.needles[2].needle_id)

    def test_render_contains_question(self):
        sample = generate_niah_id(seed=0, n_sentences=16, n_needles=2)
        rendered = sample.render()
        self.assertIn(sample.question, rendered)
        self.assertTrue(rendered.endswith("Answer:"))

    def test_value_digits(self):
        sample = generate_niah_id(seed=0, n_sentences=8, n_needles=3, value_digits=2)
        for needle in sample.needles:
            self.assertRegex(needle.value, r"^tok-[0-9a-f]{2}$")
        self.assertEqual(len(set(n.value for n in sample.needles)), 3)

    def test_rejects_impossible_requests(self):
        with self.assertRaises(ValueError):
            generate_niah_id(n_sentences=4, n_needles=5)
        with self.assertRaises(ValueError):
            generate_niah_id(n_needles=3, ask=3)
        with self.assertRaises(ValueError):
            generate_niah_id(n_sentences=0, n_needles=1)
        with self.assertRaises(ValueError):
            generate_niah_id(n_needles=2, value_digits=0)
        with self.assertRaises(ValueError):
            generate_niah_id(n_needles=17, value_digits=1)


if __name__ == "__main__":
    unittest.main()
