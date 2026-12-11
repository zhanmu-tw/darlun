"""Unit tests for the safetensors seekers (M1 io layer, DESIGN.md §5.1)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from darlun.engine.io.seekers import RemappedSeeker, SafetensorsSeeker  # noqa: E402


def test_discovery_via_index(tmp_path):
    """Sharded layout: keys come from the index json's weight_map."""
    sd = {f"w{i}": torch.randn(4, 4) for i in range(6)}
    shard_of = {k: f"model-{i % 2 + 1:05d}-of-00002.safetensors" for i, k in enumerate(sd)}
    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    save_file({k: v for k, v in sd.items() if shard_of[k] == shard1.name}, shard1)
    save_file({k: v for k, v in sd.items() if shard_of[k] == shard2.name}, shard2)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shard_of}))

    seeker = SafetensorsSeeker(tmp_path)
    assert set(seeker.keys()) == set(sd)
    for k, v in sd.items():
        assert torch.equal(seeker.get(k), v)


def test_discovery_single_file(tmp_path):
    """No index: header scan of every *.safetensors (VAE-style layout)."""
    sd = {"a": torch.randn(3), "b": torch.randn(3, 2)}
    save_file(sd, tmp_path / "diffusion_pytorch_model.safetensors")
    seeker = SafetensorsSeeker(tmp_path)
    assert set(seeker.keys()) == set(sd)
    assert torch.equal(seeker.get("a"), sd["a"])


def test_get_converts_dtype_without_polluting_cache(tmp_path):
    sd = {"a": torch.randn(3, dtype=torch.float32)}
    save_file(sd, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=1024)
    bf = seeker.get("a", dtype=torch.bfloat16)
    assert bf.dtype == torch.bfloat16
    again = seeker.get("a")  # cache hit path
    assert again.dtype == torch.float32
    assert torch.equal(again, sd["a"])


def test_lru_cache_eviction(tmp_path):
    """Budget holds ~2 tensors (400 B each); oldest evicted; touches refresh."""
    sd = {f"w{i}": torch.randn(100) for i in range(10)}
    save_file(sd, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=800)
    for i in range(5):
        seeker.get(f"w{i}")
    assert seeker.cache_stats()["bytes"] <= 800

    seeker.get("w3")  # touch w3 -> most recent
    seeker.get("w0")  # miss -> insert, evict oldest (w4)
    assert "w4" not in seeker._cache
    assert "w3" in seeker._cache and "w0" in seeker._cache
    assert torch.equal(seeker.get("w0"), sd["w0"])


def test_missing_key_raises(tmp_path):
    save_file({"a": torch.randn(2)}, tmp_path / "m.safetensors")
    with pytest.raises(KeyError):
        SafetensorsSeeker(tmp_path).get("nope")


def test_warm_preloads_into_cache(tmp_path, monkeypatch):
    """warm() eagerly reads every weight into the RAM cache (owned bytes)."""
    from darlun.engine.io import seekers

    monkeypatch.setattr(seekers, "_available_ram_bytes", lambda: 1 << 40)  # plenty
    sd = {f"w{i}": torch.randn(8) for i in range(4)}
    save_file(sd, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=1 << 20)
    seeker.warm()
    stats = seeker.cache_stats()
    assert stats["entries"] == 4
    assert stats["misses"] == 0  # warm doesn't count as generation-time I/O
    for k, v in sd.items():
        assert torch.equal(seeker.get(k), v)


def test_warm_skips_when_ram_starved(tmp_path, monkeypatch):
    """When available RAM can't hold the clone, warm() skips (streaming the
    mmap'd file beats reading it back from swap)."""
    from darlun.engine.io import seekers

    monkeypatch.setattr(seekers, "_available_ram_bytes", lambda: 1 << 20)  # 1 MB
    save_file({"a": torch.randn(4)}, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=1 << 30)  # 1 GB budget
    seeker.warm()
    assert seeker.cache_stats()["entries"] == 0  # skipped entirely
    # still readable on demand (keymap + handles intact)
    assert seeker.get("a").shape == (4,)


def test_warm_is_noop_without_budget(tmp_path):
    save_file({"a": torch.randn(4)}, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=0)
    seeker.warm()
    assert seeker.cache_stats()["entries"] == 0


def test_clear_cache_frees_but_keeps_readable(tmp_path):
    """clear_cache() drops the RAM cache; keys and handles stay usable."""
    sd = {"a": torch.randn(4), "b": torch.randn(4)}
    save_file(sd, tmp_path / "m.safetensors")
    seeker = SafetensorsSeeker(tmp_path, ram_budget_bytes=1 << 20)
    seeker.get("a")
    assert seeker.cache_stats()["entries"] == 1
    seeker.clear_cache()
    assert seeker.cache_stats()["entries"] == 0
    assert seeker.cache_stats()["bytes"] == 0
    # still readable after clearing (keymap + handles intact)
    assert torch.equal(seeker.get("b"), sd["b"])


def test_remapped_warm_skips_unused_keys(tmp_path, monkeypatch):
    """RemappedSeeker.warm() pre-reads only the keys it exposes, skipping a
    skipped visual tower / lm_head (which we never use)."""
    from darlun.engine.io import seekers

    monkeypatch.setattr(seekers, "_available_ram_bytes", lambda: 1 << 40)  # plenty
    sd = {
        "model.layers.0.w": torch.randn(4),
        "model.visual.blocks.0.weight": torch.randn(8),
        "lm_head.weight": torch.randn(8),
    }
    save_file(sd, tmp_path / "m.safetensors")
    inner = SafetensorsSeeker(tmp_path, ram_budget_bytes=1 << 20)
    remapped = RemappedSeeker(inner, {"layers.0.w": "model.layers.0.w"})
    remapped.warm()
    stats = inner.cache_stats()
    assert stats["entries"] == 1  # only the used layer warmed
    assert "model.layers.0.w" in inner._cache
    assert "model.visual.blocks.0.weight" not in inner._cache
    assert "lm_head.weight" not in inner._cache


def test_remapped_seeker_translates_and_hides(tmp_path):
    sd = {
        "model.layers.0.w": torch.randn(2),
        "visual.blocks.0.weight": torch.randn(2),
        "lm_head.weight": torch.randn(2),
    }
    save_file(sd, tmp_path / "m.safetensors")
    inner = SafetensorsSeeker(tmp_path)
    remapped = RemappedSeeker(inner, {"layers.0.w": "model.layers.0.w"})
    assert "layers.0.w" in remapped
    assert torch.equal(remapped.get("layers.0.w"), sd["model.layers.0.w"])
    assert "visual.blocks.0.weight" not in remapped
    assert "lm_head.weight" not in remapped