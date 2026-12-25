import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.ledger import TokenLedger  # noqa: E402
from memledger.sketch import SummarySketch, hashing_embedding  # noqa: E402


class TestSummarySketch(unittest.TestCase):
    def _ledger(self):
        ledger = TokenLedger()
        ledger.add(
            "The service that rotates encryption keys is called Keeper.",
            identifiers=["svc-keeper"],
            value="Keeper",
        )
        ledger.add(
            "Billing invoices are generated every Monday morning.",
            identifiers=["svc-billing"],
            value="Monday",
        )
        ledger.add(
            "Backups are stored in the cold archive for ninety days.",
            identifiers=["svc-backup"],
            value="ninety",
        )
        return ledger

    def test_build_hierarchy_and_retrieve(self):
        ledger = self._ledger()
        sketch = SummarySketch.from_ledger(
            ledger, level_sizes=(8, 16), dim=32
        )
        self.assertGreater(len(sketch), len(ledger))
        levels = {node.level for node in sketch.nodes}
        self.assertIn(1, levels)
        hits = sketch.search("which service rotates keys", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIn("Keeper", hits[0].node.text)
        span_ids = sketch.retrieve_spans("encryption key rotation", top_k=1)
        self.assertIn(0, span_ids)
        self.assertGreater(sketch.nbytes, 0)

    def test_leaf_nodes_index_all_spans(self):
        ledger = self._ledger()
        sketch = SummarySketch.from_ledger(ledger, level_sizes=(), dim=16)
        self.assertEqual(len(sketch), len(ledger))
        for span in ledger.spans():
            nodes = sketch.nodes_for_span(span.span_id)
            self.assertTrue(nodes)
            self.assertEqual(nodes[0].span_ids, (span.span_id,))

    def test_custom_embedder_and_validation(self):
        ledger = self._ledger()
        calls = []

        def embed(text):
            calls.append(text)
            return [1.0, 0.0, 0.0]

        sketch = SummarySketch.from_ledger(
            ledger, level_sizes=(), embedder=embed, dim=3
        )
        self.assertTrue(calls)
        self.assertEqual(len(sketch), 3)
        with self.assertRaises(ValueError):
            SummarySketch(level_sizes=(0,))
        with self.assertRaises(ValueError):
            SummarySketch(dim=0)
        with self.assertRaises(ValueError):
            sketch.search("q", top_k=0)
        with self.assertRaises(ValueError):
            SummarySketch(dim=4, embedder=lambda _: [1.0, 2.0]).build(ledger)

    def test_default_embedding_normalized_and_deterministic(self):
        a = hashing_embedding("alpha beta alpha", 16)
        b = hashing_embedding("alpha beta alpha", 16)
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(x * x for x in a), 1.0)

    def test_memory_state_slots(self):
        try:
            import torch
            from memledger.models.memory import MemoryState
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed")
        ledger = self._ledger()
        sketch = SummarySketch.from_ledger(ledger, level_sizes=(8,), dim=8)
        embedding = torch.nn.Embedding(64, 16)
        memory = sketch.memory_state(embedding, "key rotation", top_k=2, max_slots=1)
        self.assertIsInstance(memory, MemoryState)
        self.assertEqual(memory.tokens.shape, (1, 1, 16))
        self.assertEqual(memory.mask.shape, (1, 1))
        self.assertTrue(memory.mask.all())
        self.assertEqual(len(memory.sources or ()), 1)
        self.assertTrue(memory.sources[0].startswith("sketch:"))
        empty = SummarySketch(dim=4).memory_state(embedding, "anything")
        self.assertEqual(empty.tokens.shape[1], 0)


if __name__ == "__main__":
    unittest.main()
