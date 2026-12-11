"""End-to-end GGUF loading: load_transformer21 against a GGUF-only directory.

Builds a tiny QwenImage21Transformer, writes it to a GGUF file using the real
unsloth naming convention (``model.diffusion_model.`` prefix + fused
``img_mlp.gate_up.weight``), and verifies that ``load_transformer21`` loads it
back — keymap + reshape + gate/up split included — and produces a finite,
bit-consistent forward for both the resident (stream=False) and streamed
(stream=True) paths.

Also validates the keymap against the REAL Q4_K_M GGUF headers (skip when the
files are absent): every model parameter is covered with a matching shape.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")

from darlun.engine.loader import load_transformer21  # noqa: E402
from darlun.engine.models.qwen_image21.transformer import QwenImage21Transformer  # noqa: E402

TINY = dict(
    patch_size=1, in_channels=16, out_channels=16, num_layers=2,
    attention_head_dim=10, num_attention_heads=2, context_in_dim=64,
    mlp_ratio=2, axes_dims_rope=(2, 4, 4), eps=1e-6, causal_condition=True,
)

GGUF_DIR = Path(os.environ.get("DARLUN_GGUF_DIR", Path(__file__).resolve().parents[2] / "models" / "gguf"))
Q4_K_PATH = GGUF_DIR / "qwen-image-2.1-Q4_K_M.gguf"


def _to_gguf_tensors(sd: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """our state_dict -> unsloth GGUF layout (prefix + fused gate_up)."""
    prefix = "model.diffusion_model."
    fused: dict[str, list] = {}
    plain: dict[str, np.ndarray] = {}
    for k, v in sd.items():
        v = v.detach().float().numpy()
        if k.endswith(".img_mlp.gate_layer.weight"):
            key = k[: -len("gate_layer.weight")] + "gate_up.weight"
            fused.setdefault(key, [None, None])[0] = v
        elif k.endswith(".img_mlp.proj.weight"):
            key = k[: -len("proj.weight")] + "gate_up.weight"
            fused.setdefault(key, [None, None])[1] = v
        else:
            plain[prefix + k] = v
    for k, (gate, up) in fused.items():
        assert gate is not None and up is not None, k
        plain[prefix + k] = np.concatenate([gate, up], axis=0)  # gate first, up second
    return plain


def _write_gguf(path: Path, tensors: dict[str, np.ndarray]):
    writer = gguf.GGUFWriter(str(path), "qwen_image21")
    writer.add_name("qwen-image-2.1")
    for name, arr in tensors.items():
        writer.add_tensor(name, arr, raw_shape=arr.shape, raw_dtype=gguf.GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()


@pytest.fixture(scope="module")
def gguf_dir(tmp_path_factory):
    """A directory with ONLY config.json + a tiny unsloth-named GGUF."""
    d = tmp_path_factory.mktemp("gguf_model")
    ref = QwenImage21Transformer.from_config_dict(TINY).eval()
    _write_gguf(d / "qwen-image-2.1-Q4_K_M.gguf", _to_gguf_tensors(ref.state_dict()))
    (d / "config.json").write_text(json.dumps(TINY))
    return d, ref


def _inputs(g):
    hidden = torch.randn(1, 4, TINY["in_channels"], generator=g)
    enc = torch.randn(1, 6, TINY["context_in_dim"], generator=g)
    timestep = torch.tensor([0.5])
    img_shapes = [[(1, 2, 2)]]
    img_mask = torch.cat([torch.zeros(1, 6, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)], dim=1)
    return hidden, enc, timestep, img_shapes, img_mask


def test_load_transformer21_gguf_resident(gguf_dir):
    d, ref = gguf_dir
    model = load_transformer21(d, stream=False, dtype=torch.float32)
    g = torch.Generator().manual_seed(5)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        out = model(*inputs)
    assert torch.isfinite(out).all(), "GGUF-loaded forward produced non-finite output"
    assert torch.allclose(out, ref_out, atol=1e-6, rtol=1e-5), "GGUF round-trip diverges from source"
    print(f"\nresident GGUF load: out shape {tuple(out.shape)}, max|Δ| vs source "
          f"{(out - ref_out).abs().max().item():.2e}")


def test_load_transformer21_gguf_streamed(gguf_dir):
    d, ref = gguf_dir
    model = load_transformer21(d, stream=True, dtype=torch.float32)
    g = torch.Generator().manual_seed(6)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        out = model(*inputs)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref_out, atol=1e-6, rtol=1e-5), "streamed GGUF load diverges from source"
    # streamed blocks are back on meta after the forward (VRAM freed)
    assert all(p.is_meta for p in model.transformer_blocks.parameters())
    print(f"\nstreamed GGUF load: out shape {tuple(out.shape)}, max|Δ| vs source "
          f"{(out - ref_out).abs().max().item():.2e}")


def test_real_gguf_keymap_coverage():
    """Against the real Q4_K_M GGUF: keymap covers every model param, shapes match."""
    if not Q4_K_PATH.exists():
        pytest.skip(f"real GGUF not found at {Q4_K_PATH}")
    from darlun.engine.io.gguf_seeker import GgufSeeker
    from darlun.engine.loader import _GgufTransformer21Seeker

    config = dict(
        patch_size=1, in_channels=64, out_channels=64, num_layers=32,
        attention_head_dim=128, num_attention_heads=32, context_in_dim=4096,
        mlp_ratio=3, axes_dims_rope=(16, 56, 56), eps=1e-6, causal_condition=True,
    )
    with torch.device("meta"):
        model = QwenImage21Transformer.from_config_dict(config)
    model_params = dict(model.named_parameters())

    seeker = GgufSeeker(Q4_K_PATH)
    adapter = _GgufTransformer21Seeker(seeker)
    missing = [k for k in model_params if k not in adapter]
    assert not missing, f"real GGUF keymap missing {len(missing)} keys (first {missing[:3]})"

    bad = []
    for our_key, (kind, ckpt_key) in adapter._remap.items():
        shape = tuple(reversed(seeker.tensor_info(ckpt_key)["shape"]))
        if kind in ("gate", "up"):
            shape = (shape[0] // 2,) + shape[1:]
        if shape != tuple(model_params[our_key].shape):
            bad.append(f"{our_key}: {shape} vs {tuple(model_params[our_key].shape)}")
    assert not bad, f"real GGUF shape mismatches: {bad[:5]}"
    print(f"\nreal GGUF keymap: {len(adapter)} model keys covered, shapes verified (no data loaded)")
    seeker.close()


def _available_memory_bytes() -> int:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 1 << 40


def test_load_transformer21_real_q4_end_to_end(tmp_path):
    """load_transformer21 against the REAL Q4_K_M GGUF (reduced layers for RAM).

    The full 32-layer transformer dequantizes to ~28 GB fp32, so this loads a
    1-layer config (real block-0 weights) into a directory holding ONLY the
    real GGUF + a config.json — proving the keymap + reshape + gate/up split
    end-to-end on real data within a small-RAM box.
    """
    if not Q4_K_PATH.exists():
        pytest.skip(f"real GGUF not found at {Q4_K_PATH}")
    if _available_memory_bytes() < 2 << 30:
        pytest.skip("not enough RAM to dequant a full transformer block")

    (tmp_path / "qwen-image-2.1-Q4_K_M.gguf").symlink_to(Q4_K_PATH.resolve())
    config = dict(
        patch_size=1, in_channels=64, out_channels=64, num_layers=1,
        attention_head_dim=128, num_attention_heads=32, context_in_dim=4096,
        mlp_ratio=3, axes_dims_rope=(16, 56, 56), eps=1e-6, causal_condition=True,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))

    model = load_transformer21(tmp_path, stream=False, dtype=torch.float32)
    hidden = torch.randn(1, 4, 64)
    enc = torch.randn(1, 6, 4096)
    timestep = torch.tensor([0.5])
    img_shapes = [[(1, 2, 2)]]
    img_mask = torch.cat([torch.zeros(1, 6, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        out = model(hidden, enc, timestep, img_shapes, img_mask)
    assert torch.isfinite(out).all()
    print(f"\nreal Q4_K_M load: out {tuple(out.shape)} finite, std {out.std().item():.3f}")
