import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch

    from memledger.data.induction import InductionDataset
    from memledger.data.tokenizer import ByteTokenizer
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM

    spec = importlib.util.spec_from_file_location(
        "train_niah", ROOT / "scripts" / "train_niah.py"
    )
    train_niah = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_niah)

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestTrainLogging(unittest.TestCase):
    def test_ema_update(self):
        self.assertEqual(train_niah.update_ema(None, 2.0), 2.0)
        self.assertAlmostEqual(train_niah.update_ema(2.0, 1.0, decay=0.5), 1.5)
        with self.assertRaises(ValueError):
            train_niah.update_ema(1.0, 1.0, decay=1.0)

    def test_parse_layers(self):
        self.assertEqual(train_niah.parse_layers("1,2"), (1, 2))
        self.assertEqual(train_niah.parse_layers(" 3 "), (3,))
        with self.assertRaises(ValueError):
            train_niah.parse_layers("1,x")
        with self.assertRaises(ValueError):
            train_niah.parse_layers("")

    def test_learning_rate_schedule(self):
        schedule = train_niah.learning_rate_at
        self.assertAlmostEqual(schedule(5, 3e-4, 600, warmup=10), 1.5e-4)
        self.assertAlmostEqual(schedule(10, 3e-4, 600, warmup=10), 3e-4)
        self.assertAlmostEqual(schedule(305, 3e-4, 600, warmup=10), 1.65e-4)
        self.assertAlmostEqual(schedule(600, 3e-4, 600, warmup=10), 3e-5)
        self.assertAlmostEqual(
            schedule(600, 3e-4, 600, warmup=10, schedule="constant"), 3e-4
        )
        self.assertAlmostEqual(
            schedule(600, 3e-4, 600, warmup=10, schedule="linear"), 3e-5
        )
        self.assertAlmostEqual(
            schedule(305, 3e-4, 600, warmup=10, schedule="linear"), 1.65e-4
        )
        wsqd_peak = schedule(10, 3e-4, 600, warmup=10, schedule="wsqd")
        wsqd_mid = schedule(100, 3e-4, 600, warmup=10, schedule="wsqd")
        wsqd_end = schedule(600, 3e-4, 600, warmup=10, schedule="wsqd")
        self.assertAlmostEqual(wsqd_peak, 3e-4)
        self.assertLess(wsqd_mid, wsqd_peak)
        self.assertAlmostEqual(wsqd_end, 3e-5)
        with self.assertRaises(ValueError):
            schedule(1, 3e-4, 600, min_lr_ratio=1.5)

    def test_parse_segments_and_exit_loss(self):
        self.assertEqual(train_niah.parse_segments(""), ())
        self.assertEqual(
            train_niah.parse_segments("0:6:1,6:12:2"), ((0, 6, 1), (6, 12, 2))
        )
        with self.assertRaises(ValueError):
            train_niah.parse_segments("0:6")

        torch.manual_seed(0)
        model = MemLedgerLM(
            preset_tiny(loop_segments=((0, 1, 2), (1, 2, 2)))
        )
        x = torch.randint(0, model.cfg.vocab_size, (2, 6))
        targets = x.clone()
        out = model(x, targets=targets, output_hidden_states=True)
        loss = train_niah.exit_loss(model, out, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.layers[0].mlp.up.weight.grad)

    def test_auxiliary_loss_reaches_first_layer(self):
        torch.manual_seed(0)
        model = MemLedgerLM(preset_tiny())
        x = torch.randint(0, model.cfg.vocab_size, (2, 6))
        targets = x.clone()
        out = model(x, targets=targets, output_hidden_states=True)
        loss = train_niah.auxiliary_loss(model, out, targets, (1, 2))
        loss.backward()
        grad = model.layers[0].mlp.up.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_full_targets_are_next_token_aligned(self):
        batch = {"input_ids": torch.tensor([[10, 11, 12, 0]])}
        targets = train_niah.targets_for_batch(batch, ByteTokenizer(), "full")
        self.assertEqual(targets.tolist(), [[11, 12, -100, -100]])

    def test_fixed_validation_loss_is_deterministic(self):
        torch.manual_seed(0)
        tokenizer = ByteTokenizer()
        dataset = InductionDataset(
            n_samples=4, length=16, vocab=4, max_len=128, tokenizer=tokenizer
        )
        model = MemLedgerLM(preset_tiny(max_seq_len=256))
        first = train_niah.fixed_validation_loss(
            model, dataset, tokenizer, "answer", "cpu", n_samples=4
        )
        second = train_niah.fixed_validation_loss(
            model, dataset, tokenizer, "answer", "cpu", n_samples=4
        )
        self.assertEqual(first, second)
        self.assertTrue(torch.isfinite(torch.tensor(first)))


if __name__ == "__main__":
    unittest.main()
