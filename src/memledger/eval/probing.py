"""Layer-wise linear probes, adapted from OthelloGPT interpretability work.

The backbone stays frozen. For each residual-stream state (embedding plus one
state after every decoder layer) a small linear classifier is trained to read a
target variable (here: the induction answer). Accuracy by layer shows where that
variable becomes linearly available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ..models.hybrid import MemLedgerLM


@dataclass(frozen=True)
class Activations:
    hidden_by_layer: tuple[torch.Tensor, ...]
    labels: torch.Tensor


@dataclass(frozen=True)
class ProbeResult:
    layer: int
    train_accuracy: float
    test_accuracy: float
    train_loss: float


@torch.no_grad()
def collect_activations(
    model: MemLedgerLM,
    prompts: Sequence[torch.Tensor],
    labels: Sequence[int],
    device: str = "cpu",
) -> Activations:
    """Collect the final-prompt-position residual state at every layer."""
    if len(prompts) != len(labels):
        raise ValueError("prompts and labels must have the same length")
    if not prompts:
        raise ValueError("at least one prompt is required")

    was_training = model.training
    model.eval()
    collected: list[list[torch.Tensor]] | None = None
    try:
        for prompt, _label in zip(prompts, labels):
            ids = prompt.reshape(1, -1).to(device)
            out = model(ids, output_hidden_states=True)
            if out.hidden_states is None:
                raise RuntimeError("model did not return hidden states")
            if collected is None:
                collected = [[] for _ in out.hidden_states]
            for layer_idx, hidden in enumerate(out.hidden_states):
                collected[layer_idx].append(hidden[0, -1].detach().cpu())
    finally:
        model.train(was_training)

    assert collected is not None
    return Activations(
        hidden_by_layer=tuple(torch.stack(rows) for rows in collected),
        labels=torch.tensor(labels, dtype=torch.long),
    )


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(-1) == labels).float().mean().item())


def train_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    *,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Train one linear classifier; return train acc, test acc, final loss."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if train_x.shape[0] != train_y.shape[0] or test_x.shape[0] != test_y.shape[0]:
        raise ValueError("activation/label lengths differ")
    if train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]:
        raise ValueError("activations must be (samples, dim) with matching dim")

    generator = torch.Generator().manual_seed(seed)
    num_classes = int(max(train_y.max().item(), test_y.max().item())) + 1
    if num_classes < 2:
        raise ValueError("at least two classes are required")

    probe = nn.Linear(train_x.shape[1], num_classes)
    with torch.no_grad():
        probe.weight.normal_(0.0, 0.02, generator=generator)
        probe.bias.zero_()
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=lr, weight_decay=weight_decay
    )

    x_train = train_x.float().detach()
    y_train = train_y.long().detach()
    x_test = test_x.float().detach()
    y_test = test_y.long().detach()

    # Residual-stream scales vary sharply by layer; standardize with train stats.
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    loss = torch.tensor(0.0)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(probe(x_train), y_train)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_accuracy = _accuracy(probe(x_train), y_train)
        test_accuracy = _accuracy(probe(x_test), y_test)
    return train_accuracy, test_accuracy, float(loss.item())


def probe_layers(
    train: Activations,
    test: Activations,
    *,
    epochs: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[ProbeResult, ...]:
    """Fit one frozen-backbone linear probe per residual-stream layer."""
    if len(train.hidden_by_layer) != len(test.hidden_by_layer):
        raise ValueError("train/test layer counts differ")
    results = []
    for layer_idx, (train_x, test_x) in enumerate(
        zip(train.hidden_by_layer, test.hidden_by_layer)
    ):
        train_acc, test_acc, loss = train_linear_probe(
            train_x,
            train.labels,
            test_x,
            test.labels,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed + layer_idx,
        )
        results.append(
            ProbeResult(
                layer=layer_idx,
                train_accuracy=train_acc,
                test_accuracy=test_acc,
                train_loss=loss,
            )
        )
    return tuple(results)
