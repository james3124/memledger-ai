"""Optimizers.

RAdam (Liu et al., 2019, arXiv:1908.03265) rectifies the Adam update with a
variance-dependent term. Early in training the rectification is disabled and the
update is momentum SGD; once the variance estimate is reliable it becomes Adam.
Weight decay here is decoupled (AdamW-style).
"""

from __future__ import annotations

import math

import torch


class RAdam(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("betas must be in [0, 1)")
        if eps < 0:
            raise ValueError("eps must be non-negative")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            rho_inf = 2.0 / (1.0 - beta2) - 1.0

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("RAdam does not support sparse gradients")

                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]

                if group["weight_decay"]:
                    p.mul_(1.0 - lr * group["weight_decay"])

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - beta1**step
                m_hat = exp_avg / bias_correction1

                beta2_t = beta2**step
                rho_t = rho_inf - 2.0 * step * beta2_t / (1.0 - beta2_t)

                if rho_t > 4.0:
                    v_hat = exp_avg_sq / (1.0 - beta2_t)
                    rect = math.sqrt(
                        ((rho_t - 4.0) * (rho_t - 2.0) * rho_inf)
                        / ((rho_inf - 4.0) * (rho_inf - 2.0) * rho_t)
                    )
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr * rect)
                else:
                    p.add_(m_hat, alpha=-lr)

        return loss
