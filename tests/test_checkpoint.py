import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch

    from memledger.models.checkpoint import load_checkpoint_model
    from memledger.models.config import preset_tiny
    from memledger.models.hybrid import MemLedgerLM

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestCheckpointLoading(unittest.TestCase):
    def test_saved_config_rebuilds_architecture(self):
        torch.manual_seed(0)
        cfg = preset_tiny(
            loop_passes=2,
            loop_start=0,
            loop_end=1,
            linear_attention_every=0,
            kv_latent_dim=8,
        )
        model = MemLedgerLM(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (1, 5))
        with torch.no_grad():
            expected = model(x).logits

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            torch.save(
                {
                    "step": 7,
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                },
                path,
            )
            loaded, checkpoint = load_checkpoint_model(path, preset_tiny())

        self.assertEqual(checkpoint["step"], 7)
        self.assertEqual(loaded.cfg, cfg)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x).logits, expected)


if __name__ == "__main__":
    unittest.main()
