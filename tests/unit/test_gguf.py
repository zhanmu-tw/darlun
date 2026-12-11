"""GGUF reader + dequant tests against the real unsloth Qwen-Image-2.1 files.

Covers (DESIGN.md M3, the GGUF io layer):

1. Structural parse of both ``qwen-image-2.1-Q4_K_M.gguf`` and the F16
   reference: tensor count, type breakdown, the full tensor-name list, and the
   naming convention vs our diffusers-identity parameter names (the keymap).
2. Q4_K / Q6_K / Q8_0 dequantization, bit-exact against the numpy oracle in
   the ``gguf`` package (``gguf.quants.dequantize``, which mirrors
   ``ggml-quants.c``).
3. Numeric cross-validation: Q4_K_M dequant vs the F16 checkpoint on a sample
   of tensors across layers and shapes (cosine sim, max-abs error, finiteness).

The GGUF files are ~18 GB on disk; only mmap'd headers and small sampled
slices are materialized, so this stays green on a small-RAM box.  Tests skip
cleanly when the files are absent.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from darlun.engine.io.gguf import (  # noqa: E402
    GgufFile,
    _BLOCK_SPECS,
    dequantize_packed,
    dequantize_q4_k,
    dequantize_q6_k,
    dequantize_q8_0,
    packed_size,
    type_name,
)

GGUF_DIR = Path(os.environ.get("DARLUN_GGUF_DIR", Path(__file__).resolve().parents[2] / "models" / "gguf"))
Q4_K_PATH = GGUF_DIR / "qwen-image-2.1-Q4_K_M.gguf"
F16_PATH = GGUF_DIR / "qwen-image-2.1-F16.gguf"

NEEDS_FILES = Q4_K_PATH.exists() and F16_PATH.exists()


def _require_files():
    if not NEEDS_FILES:
        pytest.skip(f"GGUF files not found under {GGUF_DIR} (set DARLUN_GGUF_DIR)")


# ---------------------------------------------------------------------------
# structural parse + naming / keymap
# ---------------------------------------------------------------------------


def test_structural_parse_and_naming():
    """Parse both files; report count, type breakdown, and the naming pattern."""
    _require_files()
    for path in (Q4_K_PATH, F16_PATH):
        with GgufFile(path) as f:
            assert f.version == 3
            names = [t.name for t in f.tensors]
            assert len(f.tensors) == 265, f"{path.name}: expected 265 tensors, got {len(f.tensors)}"
            assert all(n.startswith("model.diffusion_model.") for n in names)
            # type breakdown
            from collections import Counter

            breakdown = Counter(type_name(t.type) for t in f.tensors)
            print(f"\n{path.name}: {len(names)} tensors; types={dict(breakdown)}")
            # naming: fused SwiGLU gate+up; no separate proj/gate_layer keys
            gate_up = [n for n in names if n.endswith(".img_mlp.gate_up.weight")]
            assert len(gate_up) == 32
            assert not any("img_mlp.proj.weight" in n or "img_mlp.gate_layer.weight" in n for n in names)

    # verbatim names (first ~30 + pattern) — printed for the keymap report
    with GgufFile(Q4_K_PATH) as f:
        names = [t.name for t in f.tensors]
    print("\nfirst 30 tensor names:")
    for n in names[:30]:
        print(f"  {n}")
    print(f"  ... ({len(names)} total)")
    print("last 3:", names[-3:])

    # the model has no 3D tensors (all 1D/2D); assert that for the record
    with GgufFile(Q4_K_PATH) as f:
        assert all(len(t.shape) <= 2 for t in f.tensors)


def test_keymap_covers_model_params():
    """The GGUF keymap (prefix strip + gate_up split) covers every model param."""
    _require_files()
    from darlun.engine.io.gguf_seeker import GgufSeeker
    from darlun.engine.loader import _GgufTransformer21Seeker
    from darlun.engine.models.qwen_image21.transformer import QwenImage21Transformer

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
    adapter_keys = set(adapter.keys())

    missing = [k for k in model_params if k not in adapter_keys]
    assert not missing, f"keymap missing {len(missing)} model keys (first {missing[:3]})"

    # shapes: every mapped tensor must match the model param shape
    bad = []
    for our_key, (kind, ckpt_key) in adapter._remap.items():
        ckpt_shape = tuple(reversed(seeker.tensor_info(ckpt_key)["shape"]))
        if kind == "gate" or kind == "up":
            ckpt_shape = (ckpt_shape[0] // 2,) + ckpt_shape[1:]
        param_shape = tuple(model_params[our_key].shape)
        if ckpt_shape != param_shape:
            bad.append(f"{our_key}: keymap {ckpt_shape} vs model {param_shape}")
    assert not bad, f"shape mismatches: {bad[:5]}"

    print(
        f"\nkeymap: {len(adapter_keys)} model keys covered "
        f"({len(model_params)} expected), gate_up splits verified"
    )
    seeker.close()


def test_keymap_bare_names_layout():
    """The keymap also handles GGUF files with bare diffusers names + separate
    gate_layer/proj (the chatrlabs layout), mapping them identity."""
    from darlun.engine.loader import _GgufTransformer21Seeker

    class _Fake:
        def keys(self):
            return [
                "img_in.weight",
                "transformer_blocks.0.img_mlp.gate_layer.weight",
                "transformer_blocks.0.img_mlp.proj.weight",
                "transformer_blocks.0.img_mlp.out.weight",
                "proj_out.weight",
            ]

    adapter = _GgufTransformer21Seeker(_Fake())
    keys = set(adapter.keys())
    assert "img_in.weight" in keys
    assert "transformer_blocks.0.img_mlp.gate_layer.weight" in keys
    assert "transformer_blocks.0.img_mlp.proj.weight" in keys
    # separate gate_layer/proj -> plain identity, no split
    assert adapter._remap["transformer_blocks.0.img_mlp.gate_layer.weight"] == ("plain", "transformer_blocks.0.img_mlp.gate_layer.weight")
    assert adapter._remap["transformer_blocks.0.img_mlp.proj.weight"] == ("plain", "transformer_blocks.0.img_mlp.proj.weight")


def test_keymap_unsloth_layout_still_splits():
    """Regression: the unsloth layout (prefix + fused gate_up) still strips the
    prefix and splits gate_up into our separate gate_layer/proj."""
    from darlun.engine.loader import _GgufTransformer21Seeker

    class _Fake:
        def keys(self):
            return ["model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight"]

    adapter = _GgufTransformer21Seeker(_Fake())
    keys = set(adapter.keys())
    assert "transformer_blocks.0.img_mlp.gate_layer.weight" in keys
    assert "transformer_blocks.0.img_mlp.proj.weight" in keys
    assert adapter._remap["transformer_blocks.0.img_mlp.gate_layer.weight"] == ("gate", "model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight")
    assert adapter._remap["transformer_blocks.0.img_mlp.proj.weight"] == ("up", "model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight")


# ---------------------------------------------------------------------------
# dequant correctness (bit-exact vs gguf.quants oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "qtype, fn, block_bytes, d_off, dmin_off",
    [
        (12, dequantize_q4_k, 144, (0, 2), (2, 4)),  # Q4_K: fp16 d @0, dmin @2
        (14, dequantize_q6_k, 210, (208, 210), None),  # Q6_K: fp16 d @208
        (8, dequantize_q8_0, 34, (0, 2), None),  # Q8_0: fp16 d @0
    ],
)
def test_dequant_bit_exact_vs_gguf_oracle(qtype, fn, block_bytes, d_off, dmin_off):
    """Our dequant is bit-identical to gguf.quants.dequantize on random blocks."""
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize as gguf_dequant

    qtype_enum = gguf.GGMLQuantizationType(qtype)
    rng = np.random.default_rng(1234 + qtype)
    packed = rng.integers(0, 256, size=(8, block_bytes), dtype=np.uint8)
    # bound the fp16 d/dmin headers so the reference doesn't overflow to inf
    d_bytes = np.frombuffer(np.float16(0.05).tobytes(), dtype=np.uint8)
    packed[:, d_off[0]: d_off[1]] = d_bytes
    if dmin_off is not None:
        dm_bytes = np.frombuffer(np.float16(0.07).tobytes(), dtype=np.uint8)
        packed[:, dmin_off[0]: dmin_off[1]] = dm_bytes

    ref = gguf_dequant(packed, qtype_enum)
    mine = fn(torch.from_numpy(packed.copy())).numpy()
    assert np.isfinite(ref).all(), "oracle overflowed (bad test block)"
    assert np.allclose(mine, ref, atol=0, rtol=0), (
        f"{type_name(qtype)} dequant diverges from gguf oracle: "
        f"max err {np.abs(mine - ref).max():.3e}"
    )
    assert np.isfinite(mine).all()


def test_q5_k_cross_checked_against_f16():
    """Q5_K has no numpy oracle here; cross-check against the F16 checkpoint."""
    _require_files()
    with GgufFile(Q4_K_PATH) as q, GgufFile(F16_PATH) as f16:
        info = q["model.diffusion_model.transformer_blocks.0.attn.to_q.weight"]
        assert info.type == 13  # Q5_K
        a = q.read_tensor(info).reshape(-1)
        b = f16.read_tensor(f16["model.diffusion_model.transformer_blocks.0.attn.to_q.weight"]).reshape(-1)
    cos = float((a * b).sum() / (a.norm() * b.norm()))
    assert cos > 0.99, f"Q5_K cosine sim {cos:.6f}"
    assert torch.isfinite(a).all()


def test_packed_size_rules():
    """packed_size accounts for block padding and passthrough itemsize."""
    assert packed_size(12, 256) == 144  # one Q4_K superblock
    assert packed_size(12, 257) == 288  # rounds up to a second block
    assert packed_size(0, 4) == 16  # F32
    assert packed_size(1, 4) == 8  # F16
    assert packed_size(30, 4) == 8  # BF16
    assert packed_size(8, 32) == 34  # Q8_0


def test_read_packed_prefix():
    """read_packed_prefix reads only the requested head of a tensor."""
    _require_files()
    with GgufFile(Q4_K_PATH) as f:
        info = f["model.diffusion_model.transformer_blocks.0.attn.to_q.weight"]
        full = f.read_packed(info)
        head = f.read_packed_prefix(info, 1000)
        assert head.numel() == 1000
        assert torch.equal(head, full[:1000])
        assert f.read_packed_prefix(info, 10**12).numel() == info.n_bytes  # clamped


# ---------------------------------------------------------------------------
# numeric cross-validation: Q4_K_M vs F16
# ---------------------------------------------------------------------------


def _dequant_prefix(reader: GgufFile, name: str, cap: int | None):
    """Dequantize the first ``cap`` weights of ``name`` (whole block multiples)."""
    info = reader[name]
    numel = info.numel
    packed = reader.read_packed(info)
    if cap is not None and numel > cap:
        spec = _BLOCK_SPECS.get(info.type)
        if spec is not None:
            _, block_bytes, block_weights = spec
            n_blocks = cap // block_weights
            numel = n_blocks * block_weights
            packed = packed[: n_blocks * block_bytes]
        else:
            # passthrough: 1 element per itemsize bytes
            from darlun.engine.io.gguf import _PASSTHROUGH, _itemsize

            numel = cap
            packed = packed[: cap * _itemsize(_PASSTHROUGH[info.type])]
    return dequantize_packed(packed, info.type, numel), info


def test_cross_validation_q4_vs_f16():
    """Q4_K_M dequant vs the F16 reference: cosine sim, max-abs error, finite."""
    _require_files()
    # (name, sample cap in weights) — spans 1D/2D, layers 0/15/31, and the
    # quant types present (Q4_K, Q5_K, Q8_0) plus passthrough (F32/BF16).
    samples = [
        ("model.diffusion_model.txt_in.text_norm.weight", None),
        ("model.diffusion_model.transformer_blocks.0.attn.norm_q.weight", None),
        ("model.diffusion_model.img_in.weight", None),
        ("model.diffusion_model.time_text_embed.timestep_embedder.linear_1.weight", None),
        ("model.diffusion_model.transformer_blocks.0.attn.to_q.weight", 4_000_000),
        ("model.diffusion_model.transformer_blocks.15.attn.to_v.weight", 4_000_000),
        ("model.diffusion_model.transformer_blocks.31.attn.to_k.weight", 4_000_000),
        ("model.diffusion_model.transformer_blocks.31.img_mlp.out.weight", 4_000_000),
    ]
    cos_range = [1.0, -1.0]
    max_err = 0.0
    with GgufFile(Q4_K_PATH) as q, GgufFile(F16_PATH) as f16:
        for name, cap in samples:
            a, info = _dequant_prefix(q, name, cap)
            b, _ = _dequant_prefix(f16, name, cap)
            a = a.reshape(-1).float()
            b = b.reshape(-1).float()
            assert a.numel() == b.numel()
            assert torch.isfinite(a).all(), f"{name}: non-finite dequant output"
            cos = float((a * b).sum() / (a.norm() * b.norm()))
            err = float((a - b).abs().max())
            cos_range[0] = min(cos_range[0], cos)
            cos_range[1] = max(cos_range[1], cos)
            max_err = max(max_err, err)
            print(
                f"  {name.split('.')[-1]:24} {type_name(info.type):5} "
                f"n={a.numel():>10}  cos={cos:.6f}  max|Δ|={err:.4f}"
            )
            assert cos > 0.99, f"{name}: cosine sim {cos:.6f} below 0.99"
    print(f"\ncross-validation: cosine sim in [{cos_range[0]:.6f}, {cos_range[1]:.6f}], "
          f"max-abs error {max_err:.4f}")
    assert cos_range[0] > 0.99


def test_dequant_speed():
    """Report Q4_K dequant throughput on CPU (MB/s of float32 output)."""
    _require_files()
    with GgufFile(Q4_K_PATH) as q:
        info = q["model.diffusion_model.transformer_blocks.0.attn.to_q.weight"]
        packed = q.read_packed(info)
    assert info.type == 13 or info.type == 12
    # time a full dequant of a 4096x4096 tensor
    t0 = time.perf_counter()
    out = dequantize_packed(packed, info.type, info.numel)
    dt = time.perf_counter() - t0
    n_bytes = out.numel() * out.element_size()
    mb_s = n_bytes / dt / 1e6
    print(f"\ndequant: {info.numel} weights -> {n_bytes/1e6:.0f} MB in {dt*1000:.0f} ms "
          f"= {mb_s:.0f} MB/s (fp32 out, {type_name(info.type)})")
    assert mb_s > 10  # sanity floor, not a benchmark gate
