"""Unit tests for darlun.harness.compare (the oracle comparison helpers)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from darlun.harness.compare import (
    assert_bit_exact,
    assert_within_tolerance,
    compare,
    diff_stats,
    iter_tensors,
)


def _t(*shape, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float32)


def test_iter_tensors_walks_nested_structures():
    obj = {"a": _t(2), "b": [_t(3), {"c": _t(4)}]}
    paths = sorted(p for p, _ in iter_tensors(obj))
    assert paths == ["a", "b[0]", "b[1].c"]


def test_iter_tensors_rejects_non_tensor_leaf():
    with pytest.raises(TypeError):
        list(iter_tensors({"x": 42}))


def test_diff_stats_identical_is_zero():
    t = _t(4, 4)
    stats = diff_stats("t", t, t.clone())
    assert stats.num_diff_elements == 0
    assert stats.max_abs == 0.0


def test_compare_bit_exact_passes_for_clone():
    obj = {"img": _t(2, 8), "ctx": _t(2, 4, 8, seed=1)}
    clone = {k: v.clone() for k, v in obj.items()}
    assert_bit_exact(obj, clone)  # must not raise


def test_assert_bit_exact_fails_on_single_ulp():
    ref = _t(100)
    got = ref.clone()
    got[7] = torch.nextafter(got[7], torch.tensor(float("inf")))
    with pytest.raises(AssertionError, match="NOT bit-identical"):
        assert_bit_exact({"x": ref}, {"x": got})


def test_assert_bit_exact_reports_key_mismatch():
    with pytest.raises(KeyError, match="tensor key mismatch"):
        assert_bit_exact({"a": _t(2)}, {"b": _t(2)})


def test_assert_bit_exact_reports_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        assert_bit_exact({"a": _t(2, 2)}, {"a": _t(4, 1)})


def test_tolerance_band_allows_small_dequant_drift():
    ref = _t(64)
    got = ref + torch.full((64,), 1e-3)  # dequant-like drift
    # atol covers near-zero refs where rtol alone would flag real drift
    assert_within_tolerance({"x": ref}, {"x": got}, rtol=1e-2, atol=2e-3)  # must not raise


def test_tolerance_band_rejects_large_drift():
    ref = _t(64)
    got = ref + 0.5
    with pytest.raises(AssertionError, match="outside tolerance"):
        assert_within_tolerance({"x": ref}, {"x": got}, rtol=1e-2)