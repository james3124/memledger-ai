"""Low-bit quantization for the KV cache.

Symmetric per-token (or per-token-per-head) quantization with a scale. Values
are stored unsigned and bit-packed along the last dimension: 2 values per byte
at 4 bits, 4 per byte at 2 bits, one byte per value at 8 bits.

Only the sequence dimension is ever indexed or concatenated, never the packed
last dimension.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

SUPPORTED_BITS = (2, 4, 8)


@dataclass
class QuantizedTensor:
    data: torch.Tensor  # uint8, packed along the last dim
    scale: torch.Tensor  # (..., 1)
    bits: int

    def __post_init__(self) -> None:
        if self.bits not in SUPPORTED_BITS:
            raise ValueError(f"bits must be one of {SUPPORTED_BITS}")

    @property
    def per_byte(self) -> int:
        return 8 // self.bits

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.data.shape[:-1], self.data.shape[-1] * self.per_byte)

    @property
    def nbytes(self) -> int:
        return (
            self.data.numel() * self.data.element_size()
            + self.scale.numel() * self.scale.element_size()
        )

    @classmethod
    def quantize(cls, x: torch.Tensor, bits: int) -> "QuantizedTensor":
        if bits not in SUPPORTED_BITS:
            raise ValueError(f"bits must be one of {SUPPORTED_BITS}")
        if x.shape[-1] % (8 // bits) != 0:
            raise ValueError("last dimension must be divisible by the packing factor")

        qmax = 2 ** (bits - 1) - 1
        scale = x.abs().amax(dim=-1, keepdim=True) / qmax
        scale = scale.clamp_min(torch.finfo(x.dtype).tiny)
        q = (x / scale).round().clamp(-qmax - 1, qmax) + (qmax + 1)
        q = q.to(torch.uint8)

        per_byte = 8 // bits
        if per_byte == 1:
            return cls(q, scale, bits)

        groups = q.view(*q.shape[:-1], -1, per_byte)
        packed = torch.zeros(groups.shape[:-1], dtype=torch.uint8, device=x.device)
        for i in range(per_byte):
            packed = packed | (groups[..., i] << (bits * i))
        return cls(packed, scale, bits)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.per_byte == 1:
            q = self.data.to(torch.int16) - 128
        else:
            values = [
                (self.data.to(torch.int16) >> (self.bits * i)) & ((1 << self.bits) - 1)
                for i in range(self.per_byte)
            ]
            q = torch.stack(values, dim=-1).reshape(*self.data.shape[:-1], -1)
            q = q - (1 << (self.bits - 1))

        out = q.to(self.scale.dtype) * self.scale
        return out if dtype is None else out.to(dtype)

    def gather(self, dim: int, index: torch.Tensor) -> "QuantizedTensor":
        target = list(self.data.shape)
        target[dim] = index.shape[1]
        data = self.data.gather(dim, _expand_index(index, target, dim))
        scale_target = list(self.scale.shape)
        scale_target[dim] = index.shape[1]
        scale = self.scale.gather(dim, _expand_index(index, scale_target, dim))
        return QuantizedTensor(data, scale, self.bits)

    def index_select(self, dim: int, index: torch.Tensor) -> "QuantizedTensor":
        if dim == self.data.dim() - 1:
            raise ValueError("cannot index the packed dimension")
        return QuantizedTensor(
            self.data.index_select(dim, index),
            self.scale.index_select(dim, index),
            self.bits,
        )

    def cat(self, other: "QuantizedTensor", dim: int) -> "QuantizedTensor":
        if self.bits != other.bits:
            raise ValueError("cannot concatenate different bit widths")
        return QuantizedTensor(
            torch.cat((self.data, other.data), dim),
            torch.cat((self.scale, other.scale), dim),
            self.bits,
        )

    def detach(self) -> "QuantizedTensor":
        return QuantizedTensor(self.data.detach(), self.scale.detach(), self.bits)

    def to(self, device: torch.device | str) -> "QuantizedTensor":
        return QuantizedTensor(
            self.data.to(device), self.scale.to(device), self.bits
        )


def _expand_index(index: torch.Tensor, target: list[int], dim: int) -> torch.Tensor:
    shape = [1] * len(target)
    shape[0] = index.shape[0]
    shape[dim] = index.shape[1]
    return index.reshape(shape).expand(*target)


def gather_cache(
    x: torch.Tensor | QuantizedTensor, dim: int, index: torch.Tensor
) -> torch.Tensor | QuantizedTensor:
    if isinstance(x, QuantizedTensor):
        return x.gather(dim, index)
    target = list(x.shape)
    target[dim] = index.shape[1]
    return x.gather(dim, _expand_index(index, target, dim))


def maybe_quantize(x: torch.Tensor, bits: int) -> torch.Tensor | QuantizedTensor:
    return x if bits >= 16 else QuantizedTensor.quantize(x, bits)


def dequantize(
    x: torch.Tensor | QuantizedTensor, dtype: torch.dtype | None = None
) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x if dtype is None else x.to(dtype)
    return x.dequantize(dtype)


def cat_cache(
    a: torch.Tensor | QuantizedTensor,
    b: torch.Tensor | QuantizedTensor,
    dim: int,
) -> torch.Tensor | QuantizedTensor:
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor):
            raise TypeError("cannot concatenate a tensor with a quantized tensor")
        return torch.cat((a, b), dim)
    if not isinstance(b, QuantizedTensor):
        raise TypeError("cannot concatenate a quantized tensor with a tensor")
    return a.cat(b, dim)


def cache_nbytes(x: torch.Tensor | QuantizedTensor) -> int:
    if isinstance(x, torch.Tensor):
        return x.numel() * x.element_size()
    return x.nbytes


def cache_detach(x: torch.Tensor | QuantizedTensor) -> torch.Tensor | QuantizedTensor:
    return x.detach()
