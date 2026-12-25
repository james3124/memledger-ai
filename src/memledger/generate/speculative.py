"""Greedy self-speculative decoding.

The bounded/compressed cache drafts tokens; the exact cache verifies them. The
output is identical to exact greedy decoding, by construction: a token is only
kept if the exact model agrees with it, and the first disagreement is replaced
by the exact model's token.

v1 requires unbounded attention caches for the verifier (no recurrent layers),
because the verifier's cache must be truncatable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..models.hybrid import MemLedgerLM, Past


@dataclass
class SpeculativeStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    exact_forwards: int = 0
    draft_forwards: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


@dataclass
class SpeculativeOutput:
    tokens: list[int]
    stats: SpeculativeStats


@torch.no_grad()
def speculative_decode(
    exact: MemLedgerLM,
    draft: MemLedgerLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    gamma: int = 4,
    eos_id: int | None = None,
) -> SpeculativeOutput:
    """Generate with a draft/verify loop; output equals exact greedy decoding."""
    if gamma < 1:
        raise ValueError("gamma must be at least 1")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if prompt_ids.dim() != 2 or prompt_ids.shape[0] != 1:
        raise ValueError("prompt_ids must be (1, T)")
    if next(exact.parameters()).device != next(draft.parameters()).device:
        raise ValueError("exact and draft models must be on the same device")
    if exact.cfg.kv_bits < 16:
        raise ValueError("speculative verification requires an unquantized exact cache")
    if any(layer.use_linear for layer in exact.layers):
        raise ValueError("speculative verification requires truncatable attention caches")

    device = next(exact.parameters()).device
    prompt = prompt_ids.to(device)

    out = exact(prompt, use_cache=True)
    exact_past: Past = out.past_key_values
    exact_logits = out.logits[:, -1]

    dout = draft(prompt, use_cache=True)
    draft_past: Past = dout.past_key_values
    draft_logits = dout.logits[:, -1]

    stats = SpeculativeStats()
    tokens: list[int] = []

    while len(tokens) < max_new_tokens:
        tok = int(exact_logits.argmax(-1))
        tokens.append(tok)
        if eos_id is not None and tok == eos_id:
            break
        if len(tokens) >= max_new_tokens:
            break

        # Commit the verified token to both caches.
        one = torch.tensor([[tok]], device=device)
        eo = exact(one, past_key_values=exact_past, use_cache=True)
        exact_past, exact_logits = eo.past_key_values, eo.logits[:, -1]
        stats.exact_forwards += 1
        do = draft(one, past_key_values=draft_past, use_cache=True)
        draft_past, draft_logits = do.past_key_values, do.logits[:, -1]
        stats.draft_forwards += 1

        # Draft gamma proposals.
        snapshot = draft_past.clone()
        base_draft_logits = draft_logits
        proposals: list[int] = []
        for _ in range(gamma):
            if proposals:
                do = draft(
                    torch.tensor([[proposals[-1]]], device=device),
                    past_key_values=draft_past,
                    use_cache=True,
                )
                draft_past, draft_logits = do.past_key_values, do.logits[:, -1]
                stats.draft_forwards += 1
            proposals.append(int(draft_logits.argmax(-1)))
        stats.proposed += gamma
        stats.rounds += 1

        # Verify all proposals in one exact forward.
        verify = exact(
            torch.tensor([proposals], device=device),
            past_key_values=exact_past,
            use_cache=True,
        )
        stats.exact_forwards += 1
        vlogits = verify.logits[0]  # (gamma, vocab)

        accepted = 0
        while accepted < gamma:
            ref = exact_logits[0] if accepted == 0 else vlogits[accepted - 1]
            if proposals[accepted] != int(ref.argmax(-1)):
                break
            accepted += 1
        stats.accepted += accepted
        for proposal in proposals[:accepted]:
            tokens.append(proposal)
            if len(tokens) >= max_new_tokens:
                return SpeculativeOutput(tokens=tokens[:max_new_tokens], stats=stats)
            if eos_id is not None and proposal == eos_id:
                return SpeculativeOutput(tokens=tokens[:max_new_tokens], stats=stats)

        # The next token is the exact correction, or the bonus token.
        if accepted < gamma:
            ref = exact_logits[0] if accepted == 0 else vlogits[accepted - 1]
            next_token = int(ref.argmax(-1))
        else:
            next_token = int(vlogits[-1].argmax(-1))

        # Drop the rejected proposals from the verifier cache.
        exact_past = verify.past_key_values.truncate(
            verify.past_key_values.length - (gamma - accepted)
        )
        exact_logits = (
            exact_logits if accepted == 0 else vlogits[accepted - 1].unsqueeze(0)
        )

        # Rewind the draft cache and replay only the accepted proposals.
        draft_past = snapshot
        draft_logits = base_draft_logits
        for proposal in proposals[:accepted]:
            do = draft(
                torch.tensor([[proposal]], device=device),
                past_key_values=draft_past,
                use_cache=True,
            )
            draft_past, draft_logits = do.past_key_values, do.logits[:, -1]
            stats.draft_forwards += 1

        # `next_token` is the argmax of exact_logits; the loop commits it next.
        assert int(exact_logits.argmax(-1)) == next_token

    return SpeculativeOutput(tokens=tokens[:max_new_tokens], stats=stats)
