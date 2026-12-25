import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.generate.speculative import speculative_decode
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


def greedy_decode(model, prompt, n):
    with torch.no_grad():
        past = None
        cur = prompt
        out = []
        for _ in range(n):
            o = model(cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
            tok = o.logits[:, -1:].argmax(-1)
            out.append(int(tok))
            cur = tok
    return out


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestSpeculative(unittest.TestCase):
    def _pair(self, draft_budget=0, draft_window=4, **kwargs):
        torch.manual_seed(0)
        exact = MemLedgerLM(preset_tiny(max_seq_len=128, **kwargs)).eval()
        draft = MemLedgerLM(
            preset_tiny(
                max_seq_len=128,
                cache_budget=draft_budget,
                cache_window=draft_window,
                **kwargs,
            )
        ).eval()
        draft.load_state_dict(exact.state_dict())
        return exact, draft

    def test_identical_draft_accepts_everything(self):
        exact, draft = self._pair()
        prompt = torch.randint(0, 256, (1, 6))
        expected = greedy_decode(exact, prompt, 12)
        out = speculative_decode(exact, draft, prompt, 12, gamma=4)
        self.assertEqual(out.tokens, expected)
        self.assertEqual(out.stats.accepted, out.stats.proposed)
        self.assertEqual(out.stats.acceptance_rate, 1.0)

    def test_bounded_draft_still_exact(self):
        exact, draft = self._pair(draft_budget=8)
        prompt = torch.randint(0, 256, (1, 6))
        expected = greedy_decode(exact, prompt, 12)
        out = speculative_decode(exact, draft, prompt, 12, gamma=4)
        self.assertEqual(out.tokens, expected)
        self.assertGreater(out.stats.proposed, 0)
        self.assertLessEqual(out.stats.accepted, out.stats.proposed)

    def test_eos_stops_generation(self):
        exact, draft = self._pair()
        prompt = torch.randint(0, 256, (1, 6))
        first = greedy_decode(exact, prompt, 1)[0]
        out = speculative_decode(exact, draft, prompt, 12, gamma=4, eos_id=first)
        self.assertEqual(out.tokens, [first])

    def test_latent_models(self):
        exact, draft = self._pair(draft_budget=8, kv_latent_dim=8)
        prompt = torch.randint(0, 256, (1, 6))
        expected = greedy_decode(exact, prompt, 10)
        out = speculative_decode(exact, draft, prompt, 10, gamma=3)
        self.assertEqual(out.tokens, expected)

    def test_truncate_rules(self):
        exact, _ = self._pair()
        prompt = torch.randint(0, 256, (1, 10))
        past = exact(prompt, use_cache=True).past_key_values
        cut = past.truncate(6)
        self.assertEqual(cut.length, 6)
        self.assertEqual(cut.layers[0].length, 6)
        with self.assertRaises(ValueError):
            cut.truncate(7)

    def test_truncate_rejects_pruned_cache(self):
        torch.manual_seed(0)
        model = MemLedgerLM(preset_tiny(max_seq_len=128, cache_budget=8, cache_window=2)).eval()
        past = None
        for _ in range(12):
            out = model(
                torch.randint(0, 256, (1, 1)), past_key_values=past, use_cache=True
            )
            past = out.past_key_values
        with self.assertRaises(ValueError):
            past.truncate(4)


if __name__ == "__main__":
    unittest.main()
