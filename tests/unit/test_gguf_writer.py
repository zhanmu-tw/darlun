"""Q8_0 quantizer + GGUF writer round-trip through the real reader.

The writer exists to feed a quantized text encoder into the *existing* GGUF read
path, so the oracle here is that reader: write_gguf -> GgufSeeker.get() ->
dequantize. Quantized 2-D weights must land within Q8 tolerance of the original;
1-D norms/biases pass through bit-exact (they stay lossless).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.io.gguf_seeker import GgufSeeker  # noqa: E402
from darlun.engine.io.gguf_writer import quantize_q8_0, write_gguf  # noqa: E402


def _roundtrip(tmp_path, tensors):
    write_gguf(tmp_path / "m.gguf", list(tensors.items()))
    seeker = GgufSeeker(tmp_path / "m.gguf")
    return {k: seeker.get(k) for k in tensors}


def test_weight_q8_roundtrip_within_tolerance(tmp_path):
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32)
    got = _roundtrip(tmp_path, {"layers.0.w": w})["layers.0.w"]

    assert got.shape == w.shape
    rel = (got - w).norm() / w.norm()
    assert rel < 5e-2  # Q8_0 ~8-bit: Frobenius error well under 5%


def test_norm_passthrough_is_bit_exact(tmp_path):
    # 1-D float weights (norms, biases) are stored lossless, not quantized
    norm = torch.randn(128, dtype=torch.float32)
    got = _roundtrip(tmp_path, {"layers.0.norm": norm})["layers.0.norm"]
    torch.testing.assert_close(got.to(torch.float32), norm, atol=0, rtol=0)


def test_nonmultiple_of_32_pads_and_unpads(tmp_path):
    torch.manual_seed(1)
    w = torch.randn(10, 13, dtype=torch.float32)  # numel 130, not a multiple of 32
    got = _roundtrip(tmp_path, {"layers.0.w": w})["layers.0.w"]
    assert got.shape == (10, 13)
    rel = (got - w).norm() / w.norm()
    assert rel < 5e-2


def test_quantize_q8_0_block_geometry():
    w = torch.randn(100, dtype=torch.float32)  # -> 4 blocks of 32 (128 after pad)
    packed = quantize_q8_0(w)
    assert packed.dtype == torch.uint8
    assert packed.numel() == 4 * 34  # ceil(100/32)=4 blocks * 34 bytes


def test_zero_tensor_stays_zero(tmp_path):
    z = torch.zeros(64, dtype=torch.float32).reshape(8, 8)
    got = _roundtrip(tmp_path, {"w": z})["w"]
    assert torch.count_nonzero(got) == 0
