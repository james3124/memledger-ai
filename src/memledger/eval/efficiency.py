"""Memory accounting for long-context KV caches and the MemLedger hierarchy.

Everything is in bytes. Every reported number must say whether it is GPU, host,
or disk resident; the 7-68 MB headline is a GPU working-set claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models.config import ModelConfig

BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3
BYTES_PER_TIB = 1024**4

_UNITS = (
    ("TiB", BYTES_PER_TIB),
    ("GiB", BYTES_PER_GIB),
    ("MiB", BYTES_PER_MIB),
    ("KiB", BYTES_PER_KIB),
)


def human_bytes(n: float) -> str:
    """Format a byte count with binary units."""
    sign = "-" if n < 0 else ""
    n = abs(float(n))
    for unit, scale in _UNITS:
        if n >= scale:
            return f"{sign}{n / scale:.2f} {unit}"
    return f"{sign}{n:.0f} B"


@dataclass(frozen=True)
class ModelSpec:
    """The KV-cache geometry of a transformer.

    Only the fields that determine KV size are kept. ``dtype_bytes`` is the
    storage width of one K or V element (2 = fp16/bf16).
    """

    name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        for field_name in ("n_layers", "n_kv_heads", "head_dim", "dtype_bytes"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")

    def kv_bytes_per_token(self) -> int:
        """K and V, for every layer, KV head, and head dimension."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.dtype_bytes

    def kv_bytes(self, tokens: int) -> int:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        return tokens * self.kv_bytes_per_token()


def kv_cache_bytes(model: ModelSpec, tokens: int, bits: float = 16.0) -> int:
    """Full-KV footprint at an average bit width (16 = fp16/bf16)."""
    if bits <= 0:
        raise ValueError("bits must be positive")
    return int(model.kv_bytes(tokens) * bits / 16.0)


@dataclass
class MemoryBudget:
    """A named set of resident components, in bytes.

    Use one budget per storage tier so GPU, host, and disk are never mixed.
    """

    components: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, nbytes: int) -> "MemoryBudget":
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        self.components[name] = self.components.get(name, 0) + nbytes
        return self

    @property
    def total(self) -> int:
        return sum(self.components.values())

    def compression_ratio(self, reference_bytes: int) -> float:
        """Reference size divided by this budget's total."""
        if self.total == 0:
            raise ZeroDivisionError("budget is empty")
        return reference_bytes / self.total

    def bytes_per_token(self, tokens: int) -> float:
        if tokens <= 0:
            raise ValueError("tokens must be positive")
        return self.total / tokens

    def table(self) -> str:
        width = max([len(k) for k in self.components] + [9])
        lines = [f"{'component'.ljust(width)}  {'MiB':>10}"]
        for name, nbytes in sorted(self.components.items(), key=lambda kv: -kv[1]):
            lines.append(f"{name.ljust(width)}  {nbytes / BYTES_PER_MIB:>10.2f}")
        lines.append(f"{'TOTAL'.ljust(width)}  {self.total / BYTES_PER_MIB:>10.2f}")
        return "\n".join(lines)


DEFAULT_RUNTIME_BYTES = 50 * BYTES_PER_MIB


def inference_footprint(
    cfg: ModelConfig,
    *,
    kv_cache_bytes: int = 0,
    ledger_bytes: int = 0,
    sketch_bytes: int = 0,
    runtime_bytes: int = DEFAULT_RUNTIME_BYTES,
    weight_bits: float = 16.0,
) -> MemoryBudget:
    """Inference budget: weights + working set + exact store + runtime.

    ``weight_bits`` is a uniform average; real deployments often keep
    embeddings or sensitive layers at higher precision.
    """
    if weight_bits <= 0:
        raise ValueError("weight_bits must be positive")
    budget = MemoryBudget()
    budget.add("weights", int(cfg.parameter_count() * weight_bits / 8))
    budget.add("kv_cache", kv_cache_bytes)
    budget.add("ledger", ledger_bytes)
    budget.add("sketch_index", sketch_bytes)
    budget.add("runtime", runtime_bytes)
    return budget
