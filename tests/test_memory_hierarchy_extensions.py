import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.config import preset_1_5b, preset_150m, preset_tiny
    from memledger.models.hybrid import MemLedgerLM, count_parameters
    from memledger.models.paging import HostKVStore
    from memledger.models.quantization import QuantizedTensor

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestCrossLayerSharing(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            preset_tiny(kv_share_layers=2)  # no latent KV
        with self.assertRaises(ValueError):
            preset_tiny(kv_latent_dim=8, kv_share_layers=0)

    def test_shared_incremental_matches_full_and_deduplicates_cache(self):
        torch.manual_seed(0)
        cfg = preset_tiny(kv_latent_dim=8, kv_share_layers=2)
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 9))
        with torch.no_grad():
            full = model(x).logits
            past = None
            last = None
            for i in range(x.shape[1]):
                out = model(x[:, i : i + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = out.logits
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)
        self.assertEqual(len(past.layers), cfg.n_layers)
        self.assertIsNotNone(past.layers[0])
        self.assertIsNone(past.layers[1])
        self.assertEqual(cfg.parameter_count(), count_parameters(model))

    def test_shared_cache_budget_still_bounded(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            kv_latent_dim=8,
            kv_share_layers=2,
            cache_budget=4,
            cache_window=2,
        )
        model = MemLedgerLM(cfg).eval()
        past = None
        with torch.no_grad():
            for _ in range(10):
                past = model(
                    torch.randint(0, cfg.vocab_size, (1, 1)),
                    past_key_values=past,
                    use_cache=True,
                ).past_key_values
        self.assertLessEqual(past.layers[0].length, 4)
        self.assertIsNone(past.layers[1])


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestSparseLatent(unittest.TestCase):
    def test_sparse_latent_matches_dense_when_all_blocks_selected(self):
        torch.manual_seed(0)
        dense_cfg = preset_tiny(kv_latent_dim=8)
        sparse_cfg = preset_tiny(
            kv_latent_dim=8,
            sparse_topk_blocks=4,
            sparse_block_size=4,
            sparse_local_blocks=0,
        )
        dense = MemLedgerLM(dense_cfg).eval()
        sparse = MemLedgerLM(sparse_cfg).eval()
        sparse.load_state_dict(dense.state_dict())
        x = torch.randint(0, sparse_cfg.vocab_size, (1, 12))
        with torch.no_grad():
            a = dense(x).logits
            b = sparse(x).logits
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_hierarchical_reference_queries_with_latent_params(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            kv_latent_dim=8,
            sparse_topk_blocks=2,
            sparse_block_size=4,
            sparse_local_blocks=1,
            sparse_selector="hierarchical",
            sparse_ref_queries=2,
        )
        model = MemLedgerLM(cfg).eval()
        self.assertIsNotNone(model.layers[0].mixer.reference_queries)
        self.assertEqual(cfg.parameter_count(), count_parameters(model))
        x = torch.randint(0, cfg.vocab_size, (1, 12))
        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.logits.shape, (1, 12, cfg.vocab_size))
        self.assertTrue(torch.isfinite(out.logits).all())


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestExtendedPaging(unittest.TestCase):
    def _decode(self, steps=12, batch_size=1, **overrides):
        torch.manual_seed(0)
        cfg = preset_tiny(
            cache_budget=4, cache_window=2, host_paging=True, **overrides
        )
        model = MemLedgerLM(cfg).eval()
        past = None
        with torch.no_grad():
            for _ in range(steps):
                past = model(
                    torch.randint(0, cfg.vocab_size, (batch_size, 1)),
                    past_key_values=past,
                    use_cache=True,
                ).past_key_values
        return model, past

    def test_multi_sequence_paging(self):
        batch_size = 2
        steps = 10
        model, past = self._decode(steps=steps, batch_size=batch_size)
        for i, layer in enumerate(past.layers):
            store = model.layers[i].mixer.host_store
            self.assertEqual(store.n_tokens + layer.length * batch_size, steps * batch_size)

    def test_quantized_gqa_and_latent_paging(self):
        for overrides in ({"kv_bits": 4}, {"kv_bits": 4, "kv_latent_dim": 8}):
            model, past = self._decode(steps=10, **overrides)
            for i, layer in enumerate(past.layers):
                store = model.layers[i].mixer.host_store
                self.assertEqual(store.n_tokens + layer.length, 10)
                self.assertGreater(store.nbytes, 0)
                ids = store.ids()
                block = store.get(ids[0])
                if isinstance(block.payload[0], QuantizedTensor):
                    self.assertEqual(block.payload[0].bits, 4)
                    fetched = store.fetch([ids[0]])
                    self.assertIsInstance(fetched[0], QuantizedTensor)
                self.assertEqual(store.search(block.keys[0], top_k=1), [ids[0]])

    def test_prefetch_warms_lru(self):
        model, _ = self._decode(steps=12, host_prefetch_k=2)
        store = model.layers[0].mixer.host_store
        self.assertGreater(store.prefetches, 0)
        direct = HostKVStore()
        a = direct.put((torch.tensor([[1.0, 0.0]]),))
        b = direct.put((torch.tensor([[0.0, 1.0]]),))
        self.assertEqual(direct.prefetch(torch.tensor([0.9, 0.1]), top_k=1), [a])
        self.assertEqual(direct.prefetches, 1)
        self.assertEqual(direct.ids()[-1], a)
        self.assertEqual(direct.ids()[0], b)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestOpMechIntegration(unittest.TestCase):
    def test_stopper_short_circuits_loop_passes(self):
        torch.manual_seed(0)
        base_cfg = preset_tiny(loop_passes=3, loop_start=1, loop_end=2)
        op_cfg = preset_tiny(
            loop_passes=3,
            loop_start=1,
            loop_end=2,
            opmech_enabled=True,
            opmech_eps=1e9,
            opmech_window=1,
        )
        base = MemLedgerLM(base_cfg).eval()
        op = MemLedgerLM(op_cfg).eval()
        op.load_state_dict(base.state_dict())
        x = torch.randint(0, base_cfg.vocab_size, (1, 6))
        with torch.no_grad():
            base_out = base(x, output_hidden_states=True)
            op_out = op(x, output_hidden_states=True)
        self.assertEqual(len(base_out.hidden_states), 5)
        self.assertEqual(len(op_out.hidden_states), 3)
        self.assertEqual(op_out.logits.shape, base_out.logits.shape)

    def test_scheduler_can_trigger_early_consolidation(self):
        torch.manual_seed(0)
        base_cfg = preset_tiny(loop_passes=3, loop_start=1, loop_end=2)
        sched_cfg = preset_tiny(
            loop_passes=3,
            loop_start=1,
            loop_end=2,
            opmech_enabled=True,
            opmech_eps=1e9,
            opmech_window=10,
            opmech_cost=1e-12,
        )
        base = MemLedgerLM(base_cfg).eval()
        sched = MemLedgerLM(sched_cfg).eval()
        sched.load_state_dict(base.state_dict())
        x = torch.randint(0, sched_cfg.vocab_size, (1, 6))
        with torch.no_grad():
            out = sched(x, output_hidden_states=True)
        self.assertEqual(len(out.hidden_states), 3)

    def test_opmech_does_not_change_cached_path(self):
        torch.manual_seed(0)
        base_cfg = preset_tiny(loop_passes=2, loop_start=0, loop_end=1)
        cfg = preset_tiny(
            loop_passes=2,
            loop_start=0,
            loop_end=1,
            opmech_enabled=True,
            opmech_eps=1e9,
            opmech_window=1,
        )
        base = MemLedgerLM(base_cfg).eval()
        model = MemLedgerLM(cfg).eval()
        model.load_state_dict(base.state_dict())
        x = torch.randint(0, cfg.vocab_size, (1, 6))
        with torch.no_grad():
            full = base(x).logits
            past = None
            last = None
            for i in range(x.shape[1]):
                out = model(x[:, i : i + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                last = out.logits
        torch.testing.assert_close(last[:, -1], full[:, -1], atol=1e-4, rtol=1e-4)


class TestNewPresets(unittest.TestCase):
    def test_preset_parameter_classes(self):
        n150 = preset_150m().parameter_count()
        self.assertGreater(n150, 140_000_000)
        self.assertLess(n150, 170_000_000)
        n15b = preset_1_5b().parameter_count()
        self.assertGreater(n15b, 1_400_000_000)
        self.assertLess(n15b, 1_750_000_000)

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_proxy_150m_matches_closed_form(self):
        cfg = preset_150m()
        self.assertEqual(cfg.parameter_count(), count_parameters(MemLedgerLM(cfg)))


if __name__ == "__main__":
    unittest.main()
