import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
    import torch.nn.functional as F

    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.linear_attention import GLAState, chunked_gla, GatedLinearAttention

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


def naive_gla(q, k, v, log_decay):
    bsz, heads, seq_len, dk = q.shape
    dv = v.shape[-1]
    state = torch.zeros(bsz, heads, dk, dv)
    outputs = []
    for t in range(seq_len):
        decay = log_decay[..., t].exp()
        state = decay[..., None, None] * state + k[..., t, :, None] * v[..., t, None, :]
        outputs.append(torch.einsum("bhd,bhde->bhe", q[..., t, :], state))
    return torch.stack(outputs, dim=2), state


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestChunkedGLA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q = torch.randn(2, 2, 9, 4)
        self.k = torch.randn(2, 2, 9, 4)
        self.v = torch.randn(2, 2, 9, 3)
        self.log_decay = F.logsigmoid(torch.randn(2, 2, 9) * 2)

    def test_matches_naive(self):
        expected, expected_state = naive_gla(self.q, self.k, self.v, self.log_decay)
        out, state = chunked_gla(self.q, self.k, self.v, self.log_decay, chunk_size=4)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state.s, expected_state, atol=1e-5, rtol=1e-5)

    def test_state_carry_across_calls(self):
        full, full_state = chunked_gla(self.q, self.k, self.v, self.log_decay, chunk_size=4)
        first, state = chunked_gla(
            self.q[..., :5, :],
            self.k[..., :5, :],
            self.v[..., :5, :],
            self.log_decay[..., :5],
            chunk_size=4,
        )
        second, state2 = chunked_gla(
            self.q[..., 5:, :],
            self.k[..., 5:, :],
            self.v[..., 5:, :],
            self.log_decay[..., 5:],
            state=state,
            chunk_size=4,
        )
        torch.testing.assert_close(torch.cat((first, second), dim=2), full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state2.s, full_state.s, atol=1e-5, rtol=1e-5)

    def test_single_token(self):
        expected, expected_state = naive_gla(self.q, self.k, self.v, self.log_decay)
        state = GLAState(torch.zeros(2, 2, 4, 3))
        pieces = []
        for t in range(9):
            out, state = chunked_gla(
                self.q[..., t : t + 1, :],
                self.k[..., t : t + 1, :],
                self.v[..., t : t + 1, :],
                self.log_decay[..., t : t + 1],
                state=state,
            )
            pieces.append(out)
        torch.testing.assert_close(torch.cat(pieces, dim=2), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state.s, expected_state, atol=1e-5, rtol=1e-5)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestLinearModel(unittest.TestCase):
    def test_all_linear_model_incremental_matches_full(self):
        torch.manual_seed(0)
        cfg = preset_tiny(linear_attention_every=1)
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            full = model(x).logits
            past = None
            last = None
            for i in range(x.shape[1]):
                out = model(x[:, i : i + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = out.logits
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)

    def test_layer_shapes(self):
        cfg = preset_tiny()
        layer = GatedLinearAttention(cfg)
        x = torch.randn(2, 5, cfg.d_model)
        out, state = layer(x, use_cache=True)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(state.s.shape, (2, cfg.n_heads, cfg.head_dim, cfg.head_dim))

    def test_dami_timescales_and_sensitivity(self):
        cfg = preset_tiny(n_layers=3, n_heads=4, gla_max_timescale=4096.0)
        timescales = cfg.gla_head_timescales()
        self.assertAlmostEqual(timescales[0], 1.0)
        self.assertAlmostEqual(timescales[-1], 4096.0)
        ratios = [b / a for a, b in zip(timescales, timescales[1:])]
        self.assertTrue(all(abs(r - ratios[0]) < 1e-9 for r in ratios))
        self.assertAlmostEqual(cfg.gla_layer_sensitivity(0), 0.25)
        self.assertAlmostEqual(cfg.gla_layer_sensitivity(1), 0.75)
        self.assertAlmostEqual(cfg.gla_layer_sensitivity(2), 0.25)

    def test_dami_gate_biases_match_timescales(self):
        cfg = preset_tiny(
            n_heads=4, gla_init_mode="dami", gla_max_timescale=4096.0
        )
        layer = GatedLinearAttention(
            cfg, sensitivity=0.25, timescales=cfg.gla_head_timescales()
        )
        decays = torch.sigmoid(layer.gate_proj.bias)
        expected = torch.tensor(
            [float(torch.exp(torch.tensor(-1.0 / tau))) for tau in cfg.gla_head_timescales()]
        )
        torch.testing.assert_close(decays, expected, atol=1e-6, rtol=1e-6)

    def test_dami_initialization_is_idempotent(self):
        cfg = preset_tiny(
            n_heads=4, gla_init_mode="dami", gla_max_timescale=4096.0
        )
        layer = GatedLinearAttention(
            cfg, sensitivity=0.25, timescales=cfg.gla_head_timescales()
        )
        before = layer.gate_proj.weight.detach().clone()
        layer.apply_dami_initialization(0.25, cfg.gla_head_timescales())
        torch.testing.assert_close(layer.gate_proj.weight, before)

    def test_dami_model_and_calibration(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            n_layers=1,
            n_heads=4,
            gla_init_mode="dami",
            linear_attention_every=1,
            gla_max_timescale=4096.0,
        )
        model = MemLedgerLM(cfg)
        mixer = model.layers[0].mixer
        self.assertFalse(torch.allclose(mixer.gate_proj.bias, mixer.gate_proj.bias[0].expand_as(mixer.gate_proj.bias)))

        batches = [torch.randint(0, cfg.vocab_size, (2, 16)) for _ in range(3)]
        model.calibrate_gla_biases(batches)

        captured = []
        handle = mixer.gate_proj.register_forward_hook(
            lambda _module, args, _output: captured.append(args[0].detach())
        )
        try:
            with torch.no_grad():
                for batch in batches:
                    model(batch)
        finally:
            handle.remove()
        logits = torch.cat(
            [
                torch.nn.functional.linear(x, mixer.gate_proj.weight, mixer.gate_proj.bias)
                for x in captured
            ],
            dim=0,
        ).reshape(-1, mixer.n_heads)
        realized = torch.sigmoid(logits).mean(dim=0)
        expected = torch.tensor(
            [float(torch.exp(torch.tensor(-1.0 / tau))) for tau in mixer.dami_timescales]
        )
        torch.testing.assert_close(realized, expected, atol=0.03, rtol=0.03)

    def test_gate_init_keeps_long_memory(self):
        layer = GatedLinearAttention(preset_tiny())
        decay = torch.sigmoid(layer.gate_proj.bias)
        horizon = 1.0 / (1.0 - decay)
        self.assertTrue((decay > 0.95).all())
        self.assertTrue((horizon > 50).all())


if __name__ == "__main__":
    unittest.main()
