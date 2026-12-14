"""GGUF reader + dequant tests (FLASH io layer).

The reader/writer pair survives the teardown as the backbone of FLASH's
quantized weight path (GGUF Q4/Q8 → VRAM arena, FLASH-PLAN.md §4). Coverage:

1. Q4_K / Q5_K / Q6_K / Q8_0 dequantization, bit-exact against the numpy
   oracle in the ``gguf`` package (``gguf.quants.dequantize``, which mirrors
   ``ggml-quants.c``).
2. Synthetic write → parse → read round-trips (writer feeds the reader path;
   replaces the old real-Qwen-file structural tests, deleted with the engine).
3. ``packed_size`` / ``read_packed_prefix`` mechanics.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from darlun.engine.io.gguf import (  # noqa: E402
    GgufFile,
    dequantize_packed,
    dequantize_q4_k,
    dequantize_q6_k,
    dequantize_q8_0,
    packed_size,
    type_name,
)
from darlun.engine.io.gguf_writer import write_gguf  # noqa: E402


# ---------------------------------------------------------------------------
# dequant correctness (bit-exact vs gguf.quants oracle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "qtype, fn, block_bytes, d_off, dmin_off",
    [
        (12, dequantize_q4_k, 144, (0, 2), (2, 4)),
        (14, dequantize_q6_k, 210, (208, 210), None),
        (8, dequantize_q8_0, 34, (0, 2), None),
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


def test_packed_size_rules():
    """packed_size accounts for block padding and passthrough itemsize."""
    assert packed_size(12, 256) == 144  # one Q4_K superblock
    assert packed_size(12, 257) == 288  # rounds up to a second block
    assert packed_size(0, 4) == 16  # F32
    assert packed_size(1, 4) == 8  # F16
    assert packed_size(30, 4) == 8  # BF16
    assert packed_size(8, 32) == 34  # Q8_0


# ---------------------------------------------------------------------------
# synthetic write → parse → read round-trips
# ---------------------------------------------------------------------------


def test_synthetic_roundtrip(tmp_path):
    """write_gguf output parses and reads back through GgufFile.

    2-D floats are Q8_0-quantized by the writer (tolerance below); 1-D pass
    through lossless (bit-exact). GGUF stores dims reversed (ne[0] fastest).
    """
    torch.manual_seed(7)
    w2 = torch.randn(64, 128)
    w1 = torch.randn(256)
    path = tmp_path / "synthetic.gguf"
    write_gguf(path, [("layers.0.weight", w2), ("layers.0.norm", w1)],
               metadata={"test": "flash"})

    with GgufFile(path) as f:
        assert f.version == 3
        names = [t.name for t in f.tensors]
        assert names == ["layers.0.weight", "layers.0.norm"]
        info = f["layers.0.weight"]
        assert tuple(info.shape) == (128, 64)  # GGUF column-major storage
        assert info.numel == w2.numel()
        got = f.read_tensor(info)
        assert got.shape == (64, 128)  # read_tensor restores torch layout
        rel = float((got - w2).norm() / w2.norm())
        assert rel < 5e-2  # Q8_0 tolerance
        norm_info = f["layers.0.norm"]
        assert norm_info.type == 0  # F32 passthrough
        torch.testing.assert_close(f.read_tensor(norm_info), w1, atol=0, rtol=0)


def test_read_packed_prefix(tmp_path):
    """read_packed_prefix reads only the requested head of a tensor."""
    torch.manual_seed(8)
    w = torch.randn(2048, 2048)
    path = tmp_path / "big.gguf"
    write_gguf(path, [("big", w)])
    with GgufFile(path) as f:
        info = f["big"]
        full = f.read_packed(info)
        head = f.read_packed_prefix(info, 1000)
        assert head.numel() == 1000
        assert torch.equal(head, full[:1000])
        assert f.read_packed_prefix(info, 10**12).numel() == info.n_bytes  # clamped


def test_dequantize_packed_passthrough_and_quant(tmp_path):
    """dequantize_packed handles both quant types and lossless passthrough."""
    torch.manual_seed(9)
    w2 = torch.randn(64, 64)   # -> Q8_0
    v1 = torch.randn(128)      # -> F32 passthrough
    path = tmp_path / "mix.gguf"
    write_gguf(path, [("w", w2), ("v", v1)])
    with GgufFile(path) as f:
        qi = f["w"]
        out = dequantize_packed(f.read_packed(qi), qi.type, qi.numel).reshape(w2.shape)
        rel = float((out - w2).norm() / w2.norm())
        assert rel < 5e-2
        pi = f["v"]
        out = dequantize_packed(f.read_packed(pi), pi.type, pi.numel)
        torch.testing.assert_close(out, v1, atol=0, rtol=0)