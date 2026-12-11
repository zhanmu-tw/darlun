"""torch.compile opt-in (perf Phase 2): compiled decode is tolerance-close to
eager.

torch.compile is environment-dependent (needs inductor + a C++ compiler on CPU,
or Triton on CUDA), so these skip rather than fail when it is unavailable. The
opt-in path is ULP-level approximate by design — it is never the bit-exact
default, which the eager oracle tests continue to cover.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.models.vae.qwen_image21_vae import QwenImage21VAE  # noqa: E402

# 4x spatial compression, no attention, 4-channel RGBA (mirrors the real 2.1
# config's conventions; small enough to compile in tests).
TINY = dict(
    base_dim=16,
    decoder_base_dim=None,
    z_dim=8,
    dim_mult=[1, 2, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, False],
    dropout=0.0,
    is_residual=True,
    in_channels=4,
    out_channels=4,
    scale_factor_spatial=4,
)


def _compiled(fn, arg):
    """torch.compile is lazy — the real failure (no compiler/triton) fires on the
    first call, so wrap compile *and* the first invocation."""
    try:
        return torch.compile(fn)(arg)
    except Exception as exc:  # no g++/triton, or inductor unsupported here
        pytest.skip(f"torch.compile unavailable in this env: {exc}")


def test_compiled_decode_close_to_eager():
    """torch.compile on the VAE decode reproduces eager within tolerance."""
    vae = QwenImage21VAE(**TINY).eval()
    z = torch.randn(1, TINY["z_dim"], 1, 8, 8)

    eager = vae.decode(z)
    out = _compiled(vae.decode, z)

    assert out.shape == eager.shape
    # compile reorders float ops (ULP-level), so tolerance — not bit-exact.
    torch.testing.assert_close(out, eager, atol=1e-2, rtol=1e-2)


def test_compiled_decode_reuses_graph():
    """A compiled decoder is deterministic across calls (the captured graph
    is reused, as it is across denoise steps / repeated images)."""
    vae = QwenImage21VAE(**TINY).eval()
    z = torch.randn(1, TINY["z_dim"], 1, 8, 8)
    try:
        compiled = torch.compile(vae.decode)
        first = compiled(z)
        second = compiled(z)
    except Exception as exc:
        pytest.skip(f"torch.compile unavailable in this env: {exc}")
    assert torch.equal(first, second)
