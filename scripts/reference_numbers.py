"""Reproduce full-KV reference numbers and the tokenizer cost decision.

Outputs:
- materialized fp16 full-KV cache sizes at 32K and 128K for the repo presets;
- embedding-parameter and storage costs for candidate vocabularies on the
  1.5B target geometry.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.tokenizer_plan import (  # noqa: E402
    REAL_MODEL_TOKENIZER,
    REAL_MODEL_VOCAB_SIZE,
    TOKENIZER_DECISION,
    TOKENIZER_SAMPLE_TOKENS,
    embedding_cost,
    embedding_cost_table,
)
from memledger.eval.efficiency import (  # noqa: E402
    human_bytes,
    full_kv_reference,
)
from memledger.models.config import (  # noqa: E402
    preset_50m,
    preset_150m,
    preset_1_5b,
)


def main() -> None:
    contexts = (32 * 1024, 128 * 1024)
    presets = (preset_50m(), preset_150m(), preset_1_5b())

    print("Full-KV fp16 reference (materialized K and V, no compression)")
    print(f"{'model':<10} {'context':>10} {'bytes/token':>13} {'full-KV':>12}")
    for cfg in presets:
        for ref in full_kv_reference(cfg, contexts):
            print(
                f"{ref.model:<10} {ref.context:>10,} "
                f"{ref.kv_bytes_per_token:>13,} {human_bytes(ref.total_bytes):>12}"
            )

    target = preset_1_5b()
    print()
    print(f"Tokenizer decision: {TOKENIZER_DECISION}")
    print(
        f"  family={REAL_MODEL_TOKENIZER}  vocab={REAL_MODEL_VOCAB_SIZE:,}  "
        f"sample_tokens={TOKENIZER_SAMPLE_TOKENS:,}"
    )
    print(
        f"  target d_model={target.d_model:,}  "
        f"total parameters={target.parameter_count():,}  tied embeddings"
    )
    model_50m = preset_50m()
    print(
        f"  50M-class preset d_model={model_50m.d_model:,}  "
        f"total parameters={model_50m.parameter_count():,}  tied embeddings"
    )
    print(f"{'vocab':>8} {'embed params':>14} {'fp16 bytes':>13} {'share':>8}")
    for cost in embedding_cost_table(target.d_model):
        print(
            f"{cost.vocab_size:>8,} {cost.parameter_count:>14,} "
            f"{human_bytes(cost.nbytes):>13} {cost.share_of(target.parameter_count()):>7.2%}"
        )
    cost_50m = embedding_cost(REAL_MODEL_VOCAB_SIZE, model_50m.d_model)
    print(
        f"  50M 64K embedding: params={cost_50m.parameter_count:,}  "
        f"bytes={human_bytes(cost_50m.nbytes)}  "
        f"share={cost_50m.share_of(model_50m.parameter_count()):.2%}"
    )


if __name__ == "__main__":
    main()
