"""Streaming loader — safetensors + GGUF into arena slots (spec §5/§6).

CPU-device arenas; the CUDA path is exercised by the gpu-marked golden test.
Peak host RAM is one tensor at a time by construction (read → H2D → drop).
"""

import pytest

pytest.importorskip("torch")
torch = pytest.importorskip("torch")

from safetensors.torch import save_file

from darlun.engine.arena import Arena
from darlun.engine.io.gguf_writer import write_gguf
from darlun.engine.loader import (
    load_gguf,
    load_safetensors,
    plan_gguf,
    plan_safetensors,
)


def _st_file(tmp_path, tensors):
    p = tmp_path / "w.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(p))
    return p


def test_safetensors_plan_then_load_exact(tmp_path):
    tensors = {"a.weight": torch.randn(8, 16), "b.norm": torch.randn(4)}
    p = _st_file(tmp_path, tensors)

    arena = Arena("cpu")
    assert plan_safetensors(p, arena) == 2
    arena.allocate()
    rep = load_safetensors(p, arena, device="cpu")

    assert rep.tensors == 2
    assert rep.format == "safetensors"
    torch.testing.assert_close(arena["a.weight"], tensors["a.weight"], atol=0, rtol=0)
    torch.testing.assert_close(arena["b.norm"], tensors["b.norm"], atol=0, rtol=0)
    # report is JSON-serializable for the metrics stream
    assert isinstance(rep.as_dict()["mb"], float)


def test_safetensors_keymap_selects_and_renames(tmp_path):
    tensors = {"wanted": torch.randn(6), "ignored": torch.randn(6)}
    p = _st_file(tmp_path, tensors)
    arena = Arena("cpu")
    plan_safetensors(p, arena, keymap={"x": "wanted"})
    arena.allocate()
    rep = load_safetensors(p, arena, keymap={"x": "wanted"}, device="cpu")
    assert rep.tensors == 1
    assert "x" in arena and "ignored" not in arena
    torch.testing.assert_close(arena["x"], tensors["wanted"], atol=0, rtol=0)


def test_gguf_plan_reverses_shapes_and_loads(tmp_path):
    w2 = torch.randn(16, 32)   # 2-D → Q8_0 by the writer
    w1 = torch.randn(64)       # 1-D → lossless passthrough
    p = tmp_path / "w.gguf"
    write_gguf(p, [("layers.0.weight", w2), ("layers.0.norm", w1)])

    arena = Arena("cpu")
    plan_gguf(p, arena)
    arena.allocate()
    assert arena["layers.0.weight"].shape == (16, 32)  # torch layout restored
    rep = load_gguf(p, arena, device="cpu")

    assert rep.tensors == 2 and rep.format == "gguf"
    rel = float((arena["layers.0.weight"] - w2).norm() / w2.norm())
    assert rel < 5e-2  # Q8 tolerance
    torch.testing.assert_close(arena["layers.0.norm"], w1, atol=0, rtol=0)


def test_gguf_keymap(tmp_path):
    p = tmp_path / "w.gguf"
    write_gguf(p, [("keep", torch.randn(8)), ("drop", torch.randn(8))])
    arena = Arena("cpu")
    plan_gguf(p, arena, keymap={"renamed": "keep"})
    arena.allocate()
    rep = load_gguf(p, arena, keymap={"renamed": "keep"}, device="cpu")
    assert rep.tensors == 1
    assert "renamed" in arena and "drop" not in arena


def test_load_report_tracks_rss_and_size(tmp_path):
    p = _st_file(tmp_path, {"w": torch.randn(1024, 1024)})
    arena = Arena("cpu")
    plan_safetensors(p, arena)
    arena.allocate()
    rep = load_safetensors(p, arena, device="cpu")
    d = rep.as_dict()
    assert d["rss_start_mb"] > 0 and d["rss_end_mb"] > 0
    assert d["mb"] == pytest.approx(4.0, abs=0.01)  # 1024² fp32
    assert d["largest_tensor_mb"] == pytest.approx(4.0, abs=0.01)