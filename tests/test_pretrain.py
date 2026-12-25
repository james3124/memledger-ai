import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch  # noqa: F401

    from memledger.data.tokenizer import ByteTokenizer

    spec = importlib.util.spec_from_file_location(
        "pretrain", ROOT / "scripts" / "pretrain.py"
    )
    pretrain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pretrain)

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestTokenizedDataset(unittest.TestCase):
    def test_write_and_iterate_tokenized_blocks(self):
        tokenizer = ByteTokenizer()
        documents = ["hello world " * 20, "another document " * 20]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.bin"
            metadata = pretrain.write_tokenized_dataset(
                documents, tokenizer, seq_len=8, output_path=path
            )
            self.assertGreater(metadata["blocks"], 0)
            self.assertTrue(path.exists())
            self.assertTrue(path.with_suffix(".json").exists())

            blocks = pretrain.iter_tokenized_blocks(path, seq_len=8)
            for _ in range(metadata["blocks"] + 1):
                block = next(blocks)
                self.assertEqual(len(block), 9)


if __name__ == "__main__":
    unittest.main()
