import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.config import (
        preset_50m_looped,
        preset_50m_stage_looped,
        preset_tiny,
    )
    from memledger.models.hybrid import MemLedgerLM, count_parameters
    from memledger.models.looping import DampGate

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestDampGate(unittest.TestCase):
    def test_interpolation_endpoints(self):
        gate = DampGate(4)
        x = torch.zeros(1, 2, 4)
        h = torch.ones(1, 2, 4)

        with torch.no_grad():
            gate.proj.bias.fill_(20.0)
            self.assertTrue(torch.allclose(gate(x, h), h, atol=1e-5))
            gate.proj.bias.fill_(-20.0)
            self.assertTrue(torch.allclose(gate(x, h), x, atol=1e-5))

    def test_shape_validation(self):
        gate = DampGate(4)
        with self.assertRaises(ValueError):
            gate(torch.zeros(1, 2, 4), torch.zeros(1, 3, 4))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestLoopedModel(unittest.TestCase):
    def test_forward_loss_and_hidden_states(self):
        torch.manual_seed(0)
        cfg = preset_tiny(loop_passes=3, loop_start=1, loop_end=2)
        model = MemLedgerLM(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 7))
        out = model(x, targets=x, output_hidden_states=True)
        self.assertEqual(out.logits.shape, (2, 7, cfg.vocab_size))
        self.assertTrue(torch.isfinite(out.loss))
        # embedding + pre-loop layer + 3 applications of the looped layer
        self.assertEqual(len(out.hidden_states), 5)
        out.loss.backward()
        self.assertIsNotNone(model.layers[1].mlp.up.weight.grad)

    def test_looped_incremental_matches_full(self):
        configs = [
            preset_tiny(loop_passes=2, loop_start=0, loop_end=1),
            preset_tiny(
                loop_passes=2,
                loop_start=0,
                loop_end=2,
                linear_attention_every=1,
            ),
            preset_tiny(
                loop_passes=2,
                loop_start=0,
                loop_end=2,
                kv_latent_dim=8,
            ),
            preset_tiny(loop_segments=((0, 1, 2), (1, 2, 3))),
        ]
        for cfg in configs:
            torch.manual_seed(0)
            model = MemLedgerLM(cfg).eval()
            x = torch.randint(0, cfg.vocab_size, (1, 8))
            with torch.no_grad():
                full = model(x).logits
                past = None
                last = None
                for i in range(x.shape[1]):
                    out = model(
                        x[:, i : i + 1], past_key_values=past, use_cache=True
                    )
                    past = out.past_key_values
                    last = out.logits
            self.assertEqual(len(past.layers), model.loop_application_count())
            torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)

    def test_stage_segments_and_pass_indices(self):
        cfg = preset_tiny(loop_segments=((0, 1, 2), (1, 2, 3)))
        model = MemLedgerLM(cfg)
        self.assertEqual(model.pass_end_hidden_indices(), (1, 2, 3, 4, 5))
        x = torch.randint(0, cfg.vocab_size, (1, 6))
        out = model(x, output_hidden_states=True)
        self.assertEqual(len(out.hidden_states), 6)

    def test_parameter_count_matches_closed_form(self):
        for cfg in (
            preset_tiny(loop_passes=3, loop_start=1, loop_end=2),
            preset_50m_looped(),
            preset_50m_stage_looped(),
        ):
            model = MemLedgerLM(cfg)
            self.assertEqual(cfg.parameter_count(), count_parameters(model))


if __name__ == "__main__":
    unittest.main()
