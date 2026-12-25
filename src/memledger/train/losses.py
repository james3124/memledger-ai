"""Training objectives for the memory hierarchy.

Implements the terms of ``docs/design.md`` Section 10:

    L = L_LM + lambda_KL L_KL + lambda_ret L_ret + lambda_route L_route
              + lambda_state L_state + lambda_budget R_budget

All losses are small differentiable helpers operating on torch tensors.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL(teacher || student) cross-entropy over the vocabulary."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
        temperature**2
    )


def retrieval_infonce(
    query: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE over query/span pairs.

    ``query``: (B, D); ``positive``: (B, D); ``negatives``: (B, K, D).
    Positive is at index 0 of the candidate set.
    """
    if query.dim() != 2 or positive.shape != query.shape:
        raise ValueError("query and positive must be (B, D) with the same shape")
    if negatives.dim() != 3 or negatives.shape[0] != query.shape[0] or negatives.shape[2] != query.shape[1]:
        raise ValueError("negatives must be (B, K, D)")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    q = F.normalize(query, dim=-1)
    p = F.normalize(positive, dim=-1)
    n = F.normalize(negatives, dim=-1)
    pos_logits = (q * p).sum(dim=-1, keepdim=True)
    neg_logits = torch.einsum("bd,bkd->bk", q, n)
    logits = torch.cat((pos_logits, neg_logits), dim=1) / temperature
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=query.device)
    return F.cross_entropy(logits, labels)


def routing_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy against oracle source labels."""
    if logits.dim() != 2 or labels.dim() != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError("logits must be (B, C) and labels (B,)")
    return F.cross_entropy(logits, labels.long())


def state_consistency_loss(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy for state tokens or squared error for continuous state."""
    if not target.is_floating_point():
        if prediction.dim() < 2:
            raise ValueError("classification predictions need a class dimension")
        if target.shape != prediction.shape[:-1]:
            raise ValueError("target must match prediction shape without its class dimension")
        return F.cross_entropy(
            prediction.reshape(-1, prediction.shape[-1]),
            target.reshape(-1).long(),
            ignore_index=-100,
        )
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    return F.mse_loss(prediction, target.detach())


def budget_regularizer(
    used_bytes: torch.Tensor | float, target_bytes: torch.Tensor | float
) -> torch.Tensor:
    """R_budget = max(0, bytes - B_target)^2."""
    if torch.is_tensor(used_bytes) or torch.is_tensor(target_bytes):
        used = torch.as_tensor(used_bytes, dtype=torch.float32)
        target = torch.as_tensor(target_bytes, dtype=torch.float32)
        return torch.clamp(used - target, min=0.0).square()
    return torch.tensor(max(0.0, float(used_bytes) - float(target_bytes)) ** 2)


def memory_objective(
    lm_loss: torch.Tensor,
    *,
    kl_loss: torch.Tensor | None = None,
    retrieval_loss: torch.Tensor | None = None,
    routing_loss: torch.Tensor | None = None,
    state_loss: torch.Tensor | None = None,
    budget_loss: torch.Tensor | None = None,
    lambda_kl: float = 0.0,
    lambda_retrieval: float = 0.0,
    lambda_routing: float = 0.0,
    lambda_state: float = 0.0,
    lambda_budget: float = 0.0,
) -> torch.Tensor:
    """Combine LM loss with the optional memory-specialization terms."""
    terms = [
        (lambda_kl, kl_loss, "kl"),
        (lambda_retrieval, retrieval_loss, "retrieval"),
        (lambda_routing, routing_loss, "routing"),
        (lambda_state, state_loss, "state"),
        (lambda_budget, budget_loss, "budget"),
    ]
    total = lm_loss
    for weight, loss, name in terms:
        if weight < 0:
            raise ValueError(f"lambda for {name} must be non-negative")
        if loss is None:
            if weight != 0:
                raise ValueError(f"lambda for {name} is set but loss is missing")
            continue
        total = total + weight * loss
    return total
