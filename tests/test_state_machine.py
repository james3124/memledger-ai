import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.generators.state_machine import (  # noqa: E402
    generate_register_machine,
    replay,
)


class TestRegisterMachine(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(generate_register_machine(seed=3), generate_register_machine(seed=3))

    def test_replay_matches_generator(self):
        sample = generate_register_machine(seed=5, n_events=200, n_registers=5)
        replayed = replay(sample.events, dict(sample.initial_state), sample.modulus)
        self.assertEqual(replayed, sample.state_dict())
        self.assertEqual(replayed[sample.target], sample.answer)

    def test_answer_is_exact_and_question_names_target(self):
        sample = generate_register_machine(seed=7, n_events=100, ask="r2")
        self.assertEqual(sample.target, "r2")
        self.assertIn("r2", sample.question)
        self.assertIn(sample.question, sample.render())
        self.assertIsInstance(sample.answer, int)
        replayed = replay(sample.events, dict(sample.initial_state), sample.modulus)
        self.assertEqual(replayed[sample.target], sample.answer)

    def test_render_includes_initial_state(self):
        sample = generate_register_machine(seed=9, n_events=3)
        rendered = sample.render()
        self.assertIn("Initial state:", rendered)
        for name, value in sample.initial_state:
            self.assertIn(f"{name}={value}", rendered)

    def test_shuffle_changes_non_commutative_state(self):
        ordered = generate_register_machine(seed=11, n_events=100)
        shuffled = generate_register_machine(seed=11, n_events=100, shuffle_events=True)
        self.assertNotEqual(ordered.state_dict(), shuffled.state_dict())

    def test_rejects_bad_sizes(self):
        with self.assertRaises(ValueError):
            generate_register_machine(n_events=0)
        with self.assertRaises(ValueError):
            generate_register_machine(n_registers=1)
        with self.assertRaises(ValueError):
            generate_register_machine(ask="r99")


if __name__ == "__main__":
    unittest.main()
