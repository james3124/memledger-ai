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
        "eval_induction", ROOT / "scripts" / "eval_induction.py"
    )
    eval_induction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_induction)

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestEvalInduction(unittest.TestCase):
    def test_evaluate_returns_metrics(self):
        torch.manual_seed(0)
        tokenizer = ByteTokenizer()
        dataset = InductionDataset(
            n_samples=3, length=8, vocab=4, max_len=128, tokenizer=tokenizer
        )
        model = MemLedgerLM(preset_tiny(max_seq_len=256)).eval()
        result = eval_induction.evaluate(model, dataset, samples=3, show=0)
        self.assertEqual(result["samples"], 3)
        self.assertGreaterEqual(result["exact"], 0.0)
        self.assertLessEqual(result["exact"], 1.0)
        self.assertGreaterEqual(result["mean_token_acc"], 0.0)
        self.assertLessEqual(result["mean_token_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
