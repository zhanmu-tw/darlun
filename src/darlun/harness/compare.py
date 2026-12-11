"""Numerical comparison helpers for the correctness oracle (DESIGN.md §4.5).

The oracle rests on two invariants:

1. **Streaming is bit-identical to full-resident.** Streaming moves tensors
   between devices but executes identical ops, so outputs must match exactly.
   Use :func:`assert_bit_exact` — any deviation is a bug.
2. **GGUF dequant paths have a documented tolerance band** vs. their bf16
   originals (dequant is lossy by design). Use :func:`assert_within_tolerance`.

Helpers are oracle-agnostic: they walk nested structures of tensors
(dict/list/tuple), so they serve T1 (synthetic architecture), T2
(loading/dequant) and T3 (end-to-end golden) tests alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch


@dataclass(frozen=True)
class DiffStats:
    """Elementwise difference statistics between a reference and a candidate."""

    path: str
    max_abs: float
    max_rel: float
    mean_abs: float
    num_diff_elements: int
    total_elements: int

    def describe(self) -> str:
        return (
            f"{self.path}: max_abs={self.max_abs:.3e} max_rel={self.max_rel:.3e} "
            f"mean_abs={self.mean_abs:.3e} differing={self.num_diff_elements}/{self.total_elements}"
        )


def iter_tensors(obj: Any, prefix: str = "") -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (path, tensor) pairs from nested dicts/lists/tuples."""
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_tensors(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from iter_tensors(v, f"{prefix}[{i}]")
    else:
        raise TypeError(f"unsupported leaf type at {prefix or '<root>'}: {type(obj).__name__}")


def diff_stats(path: str, ref: torch.Tensor, got: torch.Tensor) -> DiffStats:
    """Elementwise diff stats. Both tensors are compared in float64 on CPU."""
    if ref.shape != got.shape:
        raise ValueError(f"{path}: shape mismatch ref={tuple(ref.shape)} got={tuple(got.shape)}")
    r = ref.detach().to(torch.float64).flatten()
    g = got.detach().to(torch.float64).flatten()
    if r.numel() == 0:
        return DiffStats(path, 0.0, 0.0, 0.0, 0, 0)
    abs_diff = (r - g).abs()
    denom = r.abs().clamp_min(1e-12)
    return DiffStats(
        path=path,
        max_abs=abs_diff.max().item(),
        max_rel=(abs_diff / denom).max().item(),
        mean_abs=abs_diff.mean().item(),
        num_diff_elements=int((abs_diff > 0).sum().item()),
        total_elements=r.numel(),
    )


def compare(ref: Any, got: Any) -> list[DiffStats]:
    """Walk two matching nested structures and collect per-tensor diff stats."""
    ref_tensors = dict(iter_tensors(ref))
    got_tensors = dict(iter_tensors(got))
    missing = set(ref_tensors) - set(got_tensors)
    extra = set(got_tensors) - set(ref_tensors)
    if missing or extra:
        raise KeyError(f"tensor key mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    return [diff_stats(p, ref_tensors[p], got_tensors[p]) for p in ref_tensors]


def assert_bit_exact(ref: Any, got: Any, *, context: str = "") -> None:
    """Invariant 1: outputs must match exactly (streaming must not change numerics)."""
    for stats in compare(ref, got):
        if stats.num_diff_elements > 0:
            raise AssertionError(
                f"NOT bit-identical {context}:\n  {stats.describe()}\n"
                "Streaming placement must not alter numerics — investigate."
            )


def assert_within_tolerance(
    ref: Any, got: Any, *, rtol: float, atol: float = 0.0, context: str = ""
) -> None:
    """Invariant 2: lossy paths (GGUF dequant) must stay inside a documented band.

    Elementwise torch.allclose-style check: ``|ref - got| <= atol + rtol * |ref|``.
    """
    ref_tensors = dict(iter_tensors(ref))
    got_tensors = dict(iter_tensors(got))
    missing = set(ref_tensors) - set(got_tensors)
    extra = set(got_tensors) - set(ref_tensors)
    if missing or extra:
        raise KeyError(f"tensor key mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    for path, r in ref_tensors.items():
        g = got_tensors[path]
        if r.shape != g.shape:
            raise ValueError(f"{path}: shape mismatch ref={tuple(r.shape)} got={tuple(g.shape)}")
        r64 = r.detach().to(torch.float64)
        g64 = g.detach().to(torch.float64)
        excess = (r64 - g64).abs() - (atol + rtol * r64.abs())
        violating = excess > 0
        if violating.any():
            raise AssertionError(
                f"outside tolerance {context} (rtol={rtol}, atol={atol}): "
                f"{int(violating.sum())} violating elements at {path}, "
                f"worst excess {excess.max().item():.3e}"
            )