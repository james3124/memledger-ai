import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.data.tokenizer import ByteTokenizer
    from memledger.ledger import TokenLedger
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM
    from memledger.models.memory import ledger_memory_state, sinusoidal_positions

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestMemoryRead(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = MemLedgerLM(preset_tiny()).eval()
        self.ledger = TokenLedger(tokenizer=ByteTokenizer().encode)
        self.text = "The code for svc-abc is tok-123."
        self.ledger.add(self.text, identifiers=["svc-abc"], source="doc:1")

    def test_sinusoidal_positions(self):
        pe = sinusoidal_positions(4, 8)
        self.assertEqual(pe.shape, (4, 8))
        self.assertFalse(torch.allclose(pe[0], pe[1]))
        with self.assertRaises(ValueError):
            sinusoidal_positions(4, 7)

    def test_ledger_memory_state(self):
        memory = ledger_memory_state(self.model.tok_emb, self.ledger, "  SVC-ABC ")
        self.assertEqual(memory.tokens.shape, (1, len(self.text), self.model.cfg.d_model))
        self.assertTrue(memory.mask.all())
        self.assertEqual(len(memory.sources), memory.tokens.shape[1])
        self.assertTrue(all(s.startswith("ledger:") for s in memory.sources))

    def test_unknown_identifier_is_empty(self):
        memory = ledger_memory_state(self.model.tok_emb, self.ledger, "nope")
        self.assertEqual(memory.tokens.shape, (1, 0, self.model.cfg.d_model))
        self.assertEqual(memory.mask.shape, (1, 0))
        self.assertEqual(memory.sources, ())

    def test_max_slots(self):
        memory = ledger_memory_state(self.model.tok_emb, self.ledger, "svc-abc", max_slots=5)
        self.assertEqual(memory.tokens.shape[1], 5)
        self.assertEqual(len(memory.sources), 5)

    def test_positions_break_permutation_symmetry(self):
        ledger = TokenLedger()
        ledger.add("ab", identifiers=["x"])
        ledger.add("ba", identifiers=["y"])
        m1 = ledger_memory_state(self.model.tok_emb, ledger, "x")
        m2 = ledger_memory_state(self.model.tok_emb, ledger, "y")
        self.assertFalse(
            torch.allclose(m1.tokens.sort(dim=1).values, m2.tokens.sort(dim=1).values)
        )

    def test_model_reads_ledger_memory(self):
        memory = ledger_memory_state(self.model.tok_emb, self.ledger, "svc-abc")
        x = torch.randint(0, self.model.cfg.vocab_size, (1, 6))
        with torch.no_grad():
            with_memory = self.model(x, memory=memory).logits
            without = self.model(x).logits
        self.assertEqual(with_memory.shape, without.shape)
        self.assertFalse(torch.allclose(with_memory, without))


if __name__ == "__main__":
    unittest.main()
