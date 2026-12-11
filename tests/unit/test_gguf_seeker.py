"""Unit tests for the GGUF seeker (M3 io layer) — mirrors test_seekers.py.

The GgufSeeker is a drop-in replacement for SafetensorsSeeker: same
``keys()/__contains__/__len__/get()/get_many()/cache_stats()/close()`` surface.
The RAM cache stores PACKED uint8 bytes (the budget counts packed bytes); every
``get()`` dequantizes on demand, so cache hits still return fresh tensors.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")

from darlun.engine.io.gguf_seeker import GgufSeeker  # noqa: E402


def _write_gguf(path, tensors: dict[str, np.ndarray], ggml_type: str = "F32"):
    """Write a tiny GGUF file. ``tensors``: name -> float32 numpy array.

    Quantized types are pre-quantized via ``gguf.quants.quantize`` (the writer
    does not quantize raw floats itself — it stores the byte shape verbatim).
    """
    from gguf.quants import quantize

    qtype = getattr(gguf.GGMLQuantizationType, ggml_type)
    writer = gguf.GGUFWriter(str(path), "test")
    writer.add_name("test-model")
    for name, arr in tensors.items():
        arr = np.asarray(arr, dtype=np.float32)
        if qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(name, arr, raw_shape=arr.shape, raw_dtype=qtype)
        else:
            packed = quantize(arr, qtype)  # uint8, byte shape
            writer.add_tensor(name, packed, raw_shape=packed.shape, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()


def test_discovery_single_file_and_directory(tmp_path):
    sd = {"a": np.random.randn(3).astype(np.float32), "b": np.random.randn(3, 2).astype(np.float32)}
    _write_gguf(tmp_path / "m.gguf", sd)
    seeker = GgufSeeker(tmp_path / "m.gguf")
    assert set(seeker.keys()) == set(sd)
    assert len(seeker) == 2
    assert "a" in seeker
    for k, v in sd.items():
        assert np.allclose(seeker.get(k).numpy(), v)
    seeker.close()

    # directory mode globs *.gguf
    seeker2 = GgufSeeker(tmp_path)
    assert set(seeker2.keys()) == set(sd)
    seeker2.close()


def test_get_returns_logical_shape(tmp_path):
    """GGUF stores ne[0] fastest; get() must return the PyTorch natural shape."""
    arr = np.random.randn(3, 4).astype(np.float32)
    _write_gguf(tmp_path / "m.gguf", {"w": arr})
    seeker = GgufSeeker(tmp_path / "m.gguf")
    t = seeker.get("w")
    assert tuple(t.shape) == (3, 4), f"expected (3, 4), got {tuple(t.shape)}"
    assert np.allclose(t.numpy(), arr)
    seeker.close()


def test_get_converts_dtype_without_polluting_cache(tmp_path):
    arr = np.random.randn(3).astype(np.float32)
    _write_gguf(tmp_path / "m.gguf", {"a": arr})
    seeker = GgufSeeker(tmp_path / "m.gguf", ram_budget_bytes=1024)
    bf = seeker.get("a", dtype=torch.bfloat16)
    assert bf.dtype == torch.bfloat16
    again = seeker.get("a")  # cache-hit path
    assert again.dtype == torch.float32
    assert np.allclose(again.numpy(), arr)
    seeker.close()


def test_lru_cache_eviction(tmp_path):
    """Budget holds ~2 tensors (400 B packed each); oldest evicted; touches refresh."""
    sd = {f"w{i}": np.random.randn(100).astype(np.float32) for i in range(10)}
    _write_gguf(tmp_path / "m.gguf", sd)
    seeker = GgufSeeker(tmp_path / "m.gguf", ram_budget_bytes=800)
    for i in range(5):
        seeker.get(f"w{i}")
    assert seeker.cache_stats()["bytes"] <= 800

    seeker.get("w3")  # touch w3 -> most recent
    seeker.get("w0")  # miss -> insert, evict oldest (w4)
    assert "w4" not in seeker._cache
    assert "w3" in seeker._cache and "w0" in seeker._cache
    assert np.allclose(seeker.get("w0").numpy(), sd["w0"])
    seeker.close()


def test_missing_key_raises(tmp_path):
    _write_gguf(tmp_path / "m.gguf", {"a": np.random.randn(2).astype(np.float32)})
    with pytest.raises(KeyError):
        GgufSeeker(tmp_path / "m.gguf").get("nope")


def test_counters_increment(tmp_path):
    sd = {f"w{i}": np.random.randn(10).astype(np.float32) for i in range(3)}
    _write_gguf(tmp_path / "m.gguf", sd)
    seeker = GgufSeeker(tmp_path / "m.gguf", ram_budget_bytes=1 << 20)
    seeker.get("w0")  # miss
    seeker.get("w0")  # hit
    seeker.get("w1")  # miss
    stats = seeker.cache_stats()
    assert stats["misses"] == 2
    assert stats["hits"] == 1
    assert stats["bytes_read"] == 2 * 10 * 4  # packed F32 bytes read on 2 misses
    seeker.close()


def test_dequant_on_demand_cache_holds_packed(tmp_path):
    """get() returns dequantized fp32; the cache stores PACKED uint8 bytes."""
    arr = np.random.randn(256).astype(np.float32)
    _write_gguf(tmp_path / "m.gguf", {"q": arr}, ggml_type="Q8_0")
    seeker = GgufSeeker(tmp_path / "m.gguf", ram_budget_bytes=1 << 20)
    out = seeker.get("q")
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (256,)
    # Q8_0 dequant of random data is an approximation: close to the source
    cos = float((out.numpy() * arr).sum() / (np.linalg.norm(out.numpy()) * np.linalg.norm(arr)))
    assert cos > 0.9
    # the cache holds the packed blocks (8 x 34 = 272 bytes), not the fp32 tensor
    cached = seeker._cache["q"]
    assert cached.dtype == torch.uint8
    assert cached.numel() == 8 * 34
    assert seeker.cache_stats()["bytes"] == 8 * 34
    seeker.close()


def test_warm_preloads_packed_into_cache(tmp_path, monkeypatch):
    import numpy as np

    from darlun.engine.io import gguf_seeker

    monkeypatch.setattr(gguf_seeker, "_available_ram_bytes", lambda: 1 << 40)  # plenty
    sd = {f"w{i}": np.random.randn(64).astype(np.float32) for i in range(5)}
    for i in range(5):
        _write_gguf(tmp_path / f"m-{i}.gguf", {f"w{i}": sd[f"w{i}"]})
    seeker = GgufSeeker(sorted(tmp_path.glob("*.gguf")), ram_budget_bytes=1 << 20)

    assert seeker.cache_stats()["bytes"] == 0
    seeker.warm()
    stats = seeker.cache_stats()
    assert stats["bytes"] > 0           # packed bytes now cached
    assert stats["entries"] == 5        # all tensors pre-loaded
    # and the counters were NOT touched (startup pre-load, not generation reads)
    assert stats["misses"] == 0 and stats["bytes_read"] == 0
