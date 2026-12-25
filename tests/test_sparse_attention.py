import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
    import torch.nn.functional as F

    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM, count_parameters
    from memledger.models.sparse_attention import (
        IndexState,
        block_sparse_attention,
        select_blocks,
        select_blocks_hierarchical,
    )

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestBlockSparseAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q = torch.randn(1, 2, 16, 8)
        self.k = torch.randn(1, 2, 16, 8)
        self.v = torch.randn(1, 2, 16, 8)

    def test_dense_equivalence_when_all_blocks_selected(self):
        expected = F.scaled_dot_product_attention(self.q, self.k, self.v, is_causal=True)
        got = block_sparse_attention(
            self.q, self.k, self.v, block_size=4, topk_blocks=4, local_blocks=1
        )
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_causality(self):
        changed = self.v.clone()
        changed[:, :, 10:] = torch.randn_like(changed[:, :, 10:])
        a = block_sparse_attention(
            self.q, self.k, self.v, block_size=4, topk_blocks=2, local_blocks=1
        )
        b = block_sparse_attention(
            self.q, self.k, changed, block_size=4, topk_blocks=2, local_blocks=1
        )
        torch.testing.assert_close(a[:, :, :10], b[:, :, :10])

    def test_selection_is_causal_and_keeps_local(self):
        indices = select_blocks(self.q, self.k, block_size=4, topk_blocks=2, local_blocks=1)
        self.assertEqual(indices.shape, (1, 2, 4, 3))
        for i in range(4):
            ids = indices[0, 0, i]
            valid = ids[ids >= 0]
            self.assertTrue((valid <= i).all())
            self.assertIn(i, valid.tolist())

    def test_shared_indices_are_reused(self):
        first = select_blocks(self.q, self.k, block_size=4, topk_blocks=2, local_blocks=1)
        other_q = torch.randn_like(self.q)
        reused = select_blocks(
            other_q, self.k, block_size=4, topk_blocks=2, local_blocks=1, shared_indices=first
        )
        self.assertIs(reused, first)

    def test_shared_shape_validation(self):
        with self.assertRaises(ValueError):
            select_blocks(
                self.q,
                self.k,
                block_size=4,
                topk_blocks=2,
                local_blocks=1,
                shared_indices=torch.zeros(1, 2, 3, 3, dtype=torch.long),
            )

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            block_sparse_attention(self.q, self.k[:, :, :8], self.v)

    def test_prefix_matches_manual_dense(self):
        prefix_k = torch.randn(1, 2, 3, 8)
        prefix_v = torch.randn(1, 2, 3, 8)
        prefix_mask = torch.tensor([[1, 1, 0]])
        got = block_sparse_attention(
            self.q,
            self.k,
            self.v,
            block_size=4,
            topk_blocks=4,
            local_blocks=1,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            prefix_mask=prefix_mask,
        )
        k_all = torch.cat((prefix_k, self.k), dim=2)
        v_all = torch.cat((prefix_v, self.v), dim=2)
        memory_mask = prefix_mask[:, None, None, :].expand(1, 2, 16, 3).bool()
        causal = (
            torch.arange(16)[None, :] <= torch.arange(16)[:, None]
        )[None, None].expand(1, 2, 16, 16)
        mask = torch.cat((memory_mask, causal), dim=-1)
        expected = F.scaled_dot_product_attention(
            self.q, k_all, v_all, attn_mask=mask
        )
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_prefix_validation(self):
        with self.assertRaises(ValueError):
            block_sparse_attention(self.q, self.k, self.v, prefix_k=torch.randn(1, 2, 3, 8))
        with self.assertRaises(ValueError):
            block_sparse_attention(
                self.q,
                self.k,
                self.v,
                prefix_k=torch.randn(1, 2, 3, 8),
                prefix_v=torch.randn(1, 2, 3, 8),
                prefix_mask=torch.ones(1, 2),
            )

    def test_hierarchical_selection_is_causal_and_local(self):
        indices = select_blocks_hierarchical(
            self.q, self.k, block_size=4, topk_blocks=2, local_blocks=1, beam_width=8
        )
        self.assertEqual(indices.shape, (1, 2, 4, 3))
        for i in range(4):
            ids = indices[0, 0, i]
            valid = ids[ids >= 0]
            self.assertTrue((valid <= i).all())
            self.assertIn(i, valid.tolist())

    def test_hierarchical_all_blocks_matches_dense(self):
        indices = select_blocks_hierarchical(
            self.q, self.k, block_size=4, topk_blocks=4, local_blocks=1, beam_width=8
        )
        got = block_sparse_attention(
            self.q,
            self.k,
            self.v,
            block_size=4,
            topk_blocks=4,
            local_blocks=1,
            indices=indices,
        )
        expected = F.scaled_dot_product_attention(self.q, self.k, self.v, is_causal=True)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    def test_hierarchical_tangent_selection(self):
        torch.manual_seed(0)
        refs = torch.randn(2, 3, 8)
        indices = select_blocks_hierarchical(
            self.q,
            self.k,
            block_size=4,
            topk_blocks=2,
            local_blocks=1,
            beam_width=8,
            branching=4,
            reference_queries=refs,
            top_p=0.9,
        )
        self.assertEqual(indices.shape, (1, 2, 4, 3))
        for i in range(4):
            ids = indices[0, 0, i]
            valid = ids[ids >= 0]
            self.assertTrue((valid <= i).all())
            self.assertIn(i, valid.tolist())

    def test_index_state(self):
        state = IndexState()
        self.assertIsNone(state.indices)
        state.indices = select_blocks(self.q, self.k, 4, 2, 1)
        self.assertEqual(state.indices.shape, (1, 2, 4, 3))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestSparseModel(unittest.TestCase):
    def test_forward_with_index_reuse(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            sparse_topk_blocks=2,
            sparse_block_size=8,
            sparse_local_blocks=1,
            index_every=2,
        )
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        out = model(x, targets=x)
        self.assertEqual(out.logits.shape, (2, 16, cfg.vocab_size))
        self.assertTrue(torch.isfinite(out.loss))

    def test_hierarchical_model_forward(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            sparse_topk_blocks=2,
            sparse_block_size=8,
            sparse_selector="hierarchical",
            sparse_beam_width=8,
            index_every=2,
        )
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 16))
        out = model(x, targets=x)
        self.assertEqual(out.logits.shape, (1, 16, cfg.vocab_size))
        self.assertTrue(torch.isfinite(out.loss))

    def test_zha_parameter_count(self):
        cfg = preset_tiny(
            sparse_topk_blocks=2,
            sparse_selector="hierarchical",
            sparse_ref_queries=4,
            sparse_branching=4,
            sparse_top_p=0.9,
        )
        model = MemLedgerLM(cfg)
        self.assertEqual(cfg.parameter_count(), count_parameters(model))
        self.assertIsNotNone(model.layers[0].mixer.reference_queries)

    def test_sparse_with_memory_matches_dense(self):
        torch.manual_seed(0)
        dense_cfg = preset_tiny()
        dense = MemLedgerLM(dense_cfg).eval()
        torch.manual_seed(0)
        sparse_cfg = preset_tiny(sparse_topk_blocks=3, sparse_block_size=8)
        sparse = MemLedgerLM(sparse_cfg).eval()

        x = torch.randint(0, dense_cfg.vocab_size, (1, 8))
        memory = torch.randn(1, 3, dense_cfg.d_model)
        from memledger.models.memory import MemoryState

        with torch.no_grad():
            a = dense(x, memory=MemoryState(memory)).logits
            b = sparse(x, memory=MemoryState(memory)).logits
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
