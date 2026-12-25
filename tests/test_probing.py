import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.data.induction import ALPHABET, InductionDataset
    from memledger.eval.probing import (
        collect_activations,
        probe_layers,
        train_linear_probe,
    )
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestHiddenStates(unittest.TestCase):
    def test_hidden_states_are_optional(self):
        model = MemLedgerLM(preset_tiny()).eval()
        x = torch.randint(0, 256, (1, 5))
        self.assertIsNone(model(x).hidden_states)
        out = model(x, output_hidden_states=True)
        self.assertEqual(len(out.hidden_states), model.cfg.n_layers + 1)
        for hidden in out.hidden_states:
            self.assertEqual(hidden.shape, (1, 5, model.cfg.d_model))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestProbing(unittest.TestCase):
    def test_linear_probe_on_separable_data(self):
        torch.manual_seed(0)
        centers = torch.tensor([[-2.0, -2.0], [2.0, 2.0]])
        train_x = centers.repeat_interleave(20, dim=0) + torch.randn(40, 2) * 0.1
        train_y = torch.tensor([0] * 20 + [1] * 20)
        test_x = centers.repeat_interleave(10, dim=0) + torch.randn(20, 2) * 0.1
        test_y = torch.tensor([0] * 10 + [1] * 10)
        train_acc, test_acc, _loss = train_linear_probe(
            train_x, train_y, test_x, test_y, epochs=100
        )
        self.assertGreater(test_acc, 0.9)
        self.assertGreater(train_acc, 0.9)

    def test_collect_induction_activations(self):
        torch.manual_seed(0)
        model = MemLedgerLM(preset_tiny()).eval()
        dataset = InductionDataset(
            n_samples=3, length=8, vocab=4, max_len=64
        )
        prompts = [dataset[i].prompt_ids for i in range(3)]
        labels = [ALPHABET.index(dataset[i].answer) for i in range(3)]
        activations = collect_activations(model, prompts, labels)
        self.assertEqual(len(activations.hidden_by_layer), model.cfg.n_layers + 1)
        for hidden in activations.hidden_by_layer:
            self.assertEqual(hidden.shape, (3, model.cfg.d_model))
        self.assertEqual(activations.labels.tolist(), labels)

    def test_probe_layers(self):
        torch.manual_seed(0)
        model = MemLedgerLM(preset_tiny()).eval()
        dataset = InductionDataset(
            n_samples=8, length=8, vocab=4, max_len=64
        )
        prompts = [dataset[i].prompt_ids for i in range(8)]
        labels = [ALPHABET.index(dataset[i].answer) for i in range(8)]
        activations = collect_activations(model, prompts, labels)
        results = probe_layers(activations, activations, epochs=5)
        self.assertEqual(len(results), model.cfg.n_layers + 1)
        self.assertEqual(results[0].layer, 0)


if __name__ == "__main__":
    unittest.main()
