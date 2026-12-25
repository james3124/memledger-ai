import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.paging import HostKVStore

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestHostKVStore(unittest.TestCase):
    def test_put_get_and_lru(self):
        store = HostKVStore(max_blocks=2)
        a = store.put((torch.randn(3, 2, 4), torch.randn(3, 2, 4)))
        b = store.put((torch.randn(3, 2, 4),))
        self.assertEqual(len(store), 2)
        store.get(a)  # a becomes most recent
        c = store.put((torch.randn(3, 2, 4),))
        self.assertIn(a, store.ids())
        self.assertNotIn(b, store.ids())
        self.assertIn(c, store.ids())
        with self.assertRaises(KeyError):
            store.get(b)
        self.assertEqual(store.misses, 1)

    def test_search_returns_best_key(self):
        store = HostKVStore()
        a = store.put((torch.tensor([[1.0, 0.0, 0.0]]),))
        b = store.put((torch.tensor([[0.0, 1.0, 0.0]]),))
        self.assertEqual(store.search(torch.tensor([0.9, 0.1, 0.0])), [a])
        self.assertEqual(store.search(torch.tensor([0.0, 1.0, 0.0])), [b])
        self.assertEqual(
            set(store.search(torch.tensor([1.0, 1.0, 0.0]), top_k=2)), {a, b}
        )

    def test_fetch(self):
        store = HostKVStore()
        a = store.put((torch.ones(2, 3), torch.zeros(2, 3)))
        b = store.put((torch.full((4, 3), 2.0), torch.full((4, 3), 3.0)))
        k, v = store.fetch([a, b])
        self.assertEqual(k.shape, (6, 3))
        self.assertEqual(v.shape, (6, 3))
        self.assertTrue(torch.equal(k[:2], torch.ones(2, 3)))

    def test_nbytes_and_empty_block(self):
        store = HostKVStore()
        store.put((torch.zeros(2, 4),))
        self.assertGreater(store.nbytes, 0)
        with self.assertRaises(ValueError):
            store.put((torch.zeros(0, 4),))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestPagingInModel(unittest.TestCase):
    def _run(self, steps: int = 12, **cfg_overrides):
        torch.manual_seed(0)
        cfg = preset_tiny(
            cache_budget=4, cache_window=2, host_paging=True, **cfg_overrides
        )
        model = MemLedgerLM(cfg).eval()
        past = None
        with torch.no_grad():
            for _ in range(steps):
                out = model(
                    torch.randint(0, cfg.vocab_size, (1, 1)),
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
        return model, past, steps

    def test_tokens_are_preserved(self):
        model, past, steps = self._run()
        for i, layer in enumerate(past.layers):
            self.assertLessEqual(layer.length, 4)
            store = model.layers[i].mixer.host_store
            self.assertEqual(store.n_tokens + layer.length, steps)

    def test_latent_paging(self):
        model, past, steps = self._run(kv_latent_dim=8)
        for i, layer in enumerate(past.layers):
            self.assertLessEqual(layer.length, 4)
            store = model.layers[i].mixer.host_store
            self.assertEqual(store.n_tokens + layer.length, steps)

    def test_retrieval_by_stored_key(self):
        model, _, _ = self._run()
        store = model.layers[0].mixer.host_store
        self.assertGreater(len(store), 0)
        block_id = store.ids()[0]
        block = store.get(block_id)
        self.assertIn(block_id, store.search(block.keys[0], top_k=3))

    def test_retrieve_host_api(self):
        model, _, _ = self._run()
        store = model.layers[0].mixer.host_store
        block = store.get(store.ids()[0])
        blocks = model.retrieve_host(0, block.keys[0], top_k=1)
        self.assertEqual(len(blocks), 1)

    def test_disabled_by_default(self):
        model = MemLedgerLM(preset_tiny())
        with self.assertRaises(ValueError):
            model.retrieve_host(0, torch.randn(2, 16))


if __name__ == "__main__":
    unittest.main()
