"""Real-arithmetic RoPE must match the complex (bit-exact) default.

The complex path (diffusers ``use_real=False``) is the bit-exact default. The
real ``(cos, sin)`` path exists only so torch.compile can trace the attention
blocks (inductor can't codegen ``view_as_complex``). It is ULP-level vs the
default — the same rotation computed as two real multiply-adds instead of one
complex multiply — so the gate is a tight float32 tolerance, not bit-exactness.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.models.qwen_image21.transformer import (  # noqa: E402
    QwenImage21Rope,
    apply_rope,
)


def test_apply_rope_real_matches_complex():
    torch.manual_seed(0)
    b, s, h, d = 2, 5, 4, 8  # d even: D/2=4 complex pairs
    x = torch.randn(b, s, h, d, dtype=torch.float32)
    angle = torch.randn(s, d // 2, dtype=torch.float32)
    freqs_cis = torch.polar(torch.ones_like(angle), angle)  # (S, D/2) complex64

    out_complex = apply_rope(x, freqs_cis)
    out_real = apply_rope(x, (freqs_cis.real, freqs_cis.imag))

    assert out_complex.shape == out_real.shape == (b, s, h, d)
    # same rotation, different rounding — exact in float32 up to fp noise
    torch.testing.assert_close(out_real, out_complex, atol=1e-6, rtol=1e-6)


def test_rope_use_real_returns_cos_sin_tuple():
    torch.manual_seed(0)
    axes = (2, 4, 4)  # D = 10, D/2 = 5
    mask = torch.tensor([False, False, True, True, True, True])  # 2 text + 1x2x2 image
    shapes = [(1, 2, 2)]

    complex_rope = QwenImage21Rope(theta=10000, axes_dim=list(axes), use_real=False)
    real_rope = QwenImage21Rope(theta=10000, axes_dim=list(axes), use_real=True)

    cis = complex_rope(shapes, mask, device=torch.device("cpu"))          # (S, D/2) complex
    cos, sin = real_rope(shapes, mask, device=torch.device("cpu"))        # (S, D/2), (S, D/2)

    assert torch.is_complex(cis)
    assert not torch.is_complex(cos) and not torch.is_complex(sin)
    # the real tables are exactly the complex table's real/imag halves
    torch.testing.assert_close(cos, cis.real)
    torch.testing.assert_close(sin, cis.imag)
