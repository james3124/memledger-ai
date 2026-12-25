"""Checkpoint loading using the model configuration saved with the weights."""

from __future__ import annotations

from pathlib import Path

import torch

from .config import ModelConfig
from .hybrid import MemLedgerLM


def load_checkpoint_model(
    path: str | Path,
    default_cfg: ModelConfig,
    device: str = "cpu",
) -> tuple[MemLedgerLM, dict]:
    """Load a local trainer checkpoint and rebuild its saved architecture.

    Checkpoints are pickle-based trainer files; only load trusted local files.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config") if isinstance(checkpoint, dict) else None
    cfg = ModelConfig(**saved_config) if isinstance(saved_config, dict) else default_cfg
    model = MemLedgerLM(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint
