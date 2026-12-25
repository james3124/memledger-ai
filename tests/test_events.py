import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.generators.state_machine import generate_register_machine  # noqa: E402
from memledger.events import EventLog  # noqa: E402


class TestEventLog(unittest.TestCase):
    def test_generic_append_checkpoint_replay(self):
        log = EventLog(0, lambda state, payload: state + payload, checkpoint_every=3)
        for i in range(1, 9):
            log.append(i, text=f"+{i}")
        self.assertEqual(len(log), 8)
        self.assertEqual(log.state, 36)
        self.assertEqual(log.checkpoints, (0, 3, 6))
        self.assertEqual(log.state_at(), 36)
        self.assertEqual(log.state_at(0), 0)
        self.assertEqual(log.state_at(4), 10)
        self.assertEqual(log.replay(7), 28)
        with self.assertRaises(ValueError):
            log.state_at(9)
        with self.assertRaises(ValueError):
            log.state_at(-1)
        self.assertGreater(log.nbytes, 0)

        # Mutating the returned state must not corrupt the log.
        state = log.state
        state = state + 100
        self.assertEqual(log.state, 36)

    def test_register_machine_exact_replay(self):
        sample = generate_register_machine(seed=3, n_events=120, n_registers=4)
        log = EventLog.from_register_machine(sample, checkpoint_every=25)
        self.assertEqual(len(log), 120)
        self.assertEqual(log.state, dict(sample.final_state))
        self.assertEqual(log.answer(sample.target), sample.answer)
        for upto in (0, 1, 24, 25, 99, 120):
            replayed = log.state_at(upto)
            manual = dict(sample.initial_state)
            from memledger.data.generators.state_machine import replay

            for event in sample.events[:upto]:
                manual = replay((event,), manual, sample.modulus)
            self.assertEqual(replayed, manual)

    def test_checkpoint_every_zero_and_validation(self):
        with self.assertRaises(ValueError):
            EventLog(0, lambda s, p: s, checkpoint_every=-1)
        with self.assertRaises(ValueError):
            EventLog(0, None)  # type: ignore[arg-type]
        log = EventLog({"x": 0}, lambda s, p: {**s, "x": s["x"] + p}, checkpoint_every=0)
        log.append(2, text="add 2")
        log.append(3, text="add 3")
        self.assertEqual(log.checkpoints, (0,))
        self.assertEqual(log.state, {"x": 5})
        self.assertEqual(log.state_at(1), {"x": 2})
        with self.assertRaises(KeyError):
            log.answer("missing")

    def test_tokenizer_and_tokens_accounting(self):
        log = EventLog(
            0,
            lambda s, p: s + p,
            tokenizer=lambda text: text.encode("utf-8"),
        )
        log.append(1, text="abc")
        log.extend([(2, "de"), 3])
        self.assertEqual(log.n_tokens, 5)
        self.assertEqual(log.state, 6)
        self.assertEqual(log.events[0].tokens, (97, 98, 99))


if __name__ == "__main__":
    unittest.main()
