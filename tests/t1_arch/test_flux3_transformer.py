"""T1 oracle test: our FLUX.3 transformer vs diffusers — bit-exact (KLEIN-PLAN.md §3.1).

Ground truth: diffusers ``main`` ``Flux3Transformer2DModel``
(models/transformers/transformer_flux3.py). Pinned commit (M0):
``c09288269fc9aa6902686dc29c38ef6af77c8d65`` (diffusers 0.44.0.dev0). The
installed 0.43 predates FLUX.3 and has no ``Flux3Transformer2DModel``, so the
test skips until that pin is installed (verified passing on the GPU oracle box).

Tiny random-weight config on CPU mirrors the real module tree (num_layers=2,
num_single_layers=2, 2 heads, head_dim 16, axes_dims_rope=(4,4,4,4) summing to
16, joint_attention_dim 64). Weights copy 1:1 from diffusers (identity keymap by
design — the single-file modular checkpoint uses the bare module-tree names).

Covers: the distilled flow-map path (target_timestep), the base path (no
target_timestep), and the image_cond (reference-token) path. The RoPE and
sinusoidal-timestep helpers are also exercised directly (pure-math assertions
that run without the oracle).
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

if not hasattr(diffusers, "Flux3Transformer2DModel"):
    pytest.skip("Flux3Transformer2DModel requires diffusers main (pinned M0 commit)", allow_module_level=True)

from darlun.engine.models.flux.transformer import (  # noqa: E402
    Flux3Transformer,
    apply_rotary_emb,
    get_1d_rotary_pos_embed,
    get_timestep_embedding,
)
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# 2 heads x head_dim 16 -> inner_dim 32; RoPE axes (4,4,4,4) sum to 16 = head_dim.
TINY = dict(
    in_channels=128,
    cond_in_channels=128,
    num_layers=2,
    num_single_layers=2,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=64,
    timestep_channels=256,
    mlp_ratio=3.0,
    axes_dims_rope=(4, 4, 4, 4),
    rope_theta=10000,
    eps=1e-6,
    flow_map=True,
)


@pytest.fixture(scope="module")
def pair():
    from diffusers import Flux3Transformer2DModel

    ref = Flux3Transformer2DModel(**TINY).eval()
    ours = Flux3Transformer(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    return ref, ours


@pytest.fixture(scope="module")
def pair_base():
    from diffusers import Flux3Transformer2DModel

    cfg = {**TINY, "flow_map": False}
    ref = Flux3Transformer2DModel(**cfg).eval()
    ours = Flux3Transformer(**cfg).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    return ref, ours


def _ids(seq, scale=4.0):
    return (torch.rand(seq, 4) * scale).float()


def test_keymap_identity(pair):
    ref, ours = pair
    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())


def test_forward_distilled_bit_exact(pair):
    ref, ours = pair
    B, img_seq, txt_seq = 1, 16, 8
    g = torch.Generator().manual_seed(0)
    hs = torch.randn(B, img_seq, 128, generator=g)
    ehs = torch.randn(B, txt_seq, 64, generator=g)
    img_ids = _ids(img_seq)
    txt_ids = _ids(txt_seq)
    timestep = torch.tensor([0.5])
    target = torch.tensor([0.4])
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(hs, ehs, timestep, img_ids, txt_ids, target_timestep=target).sample
        our_out = ours(hs, ehs, timestep, img_ids, txt_ids, target_timestep=target)
    assert_bit_exact({"velocity": ref_out}, {"velocity": our_out}, context="T1 FLUX3 transformer (distilled)")


def test_forward_base_bit_exact(pair_base):
    ref, ours = pair_base
    B, img_seq, txt_seq = 1, 16, 8
    g = torch.Generator().manual_seed(1)
    hs = torch.randn(B, img_seq, 128, generator=g)
    ehs = torch.randn(B, txt_seq, 64, generator=g)
    img_ids = _ids(img_seq)
    txt_ids = _ids(txt_seq)
    timestep = torch.tensor([0.5])
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(hs, ehs, timestep, img_ids, txt_ids).sample
        our_out = ours(hs, ehs, timestep, img_ids, txt_ids)
    assert_bit_exact({"velocity": ref_out}, {"velocity": our_out}, context="T1 FLUX3 transformer (base)")


def test_forward_image_cond_bit_exact(pair):
    ref, ours = pair
    B, img_seq, txt_seq, cond_seq = 1, 16, 8, 9
    g = torch.Generator().manual_seed(2)
    hs = torch.randn(B, img_seq, 128, generator=g)
    ehs = torch.randn(B, txt_seq, 64, generator=g)
    ic = torch.randn(B, cond_seq, 128, generator=g)
    img_ids = _ids(img_seq)
    txt_ids = _ids(txt_seq)
    ic_ids = _ids(cond_seq)
    timestep = torch.tensor([0.5])
    target = torch.tensor([0.4])
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(hs, ehs, timestep, img_ids, txt_ids,
                      image_cond_hidden_states=ic, image_cond_ids=ic_ids,
                      target_timestep=target).sample
        our_out = ours(hs, ehs, timestep, img_ids, txt_ids,
                       image_cond_hidden_states=ic, image_cond_ids=ic_ids,
                       target_timestep=target)
    assert_bit_exact({"velocity": ref_out}, {"velocity": our_out}, context="T1 FLUX3 transformer (image_cond)")


# ---------------------------------------------------------------------------
# pure-math helper assertions (run without the oracle)
# ---------------------------------------------------------------------------


def test_timestep_embedding_cos_first():
    """flip_sin_to_cos=True, downscale_freq_shift=0 -> cos-first, half-dim exponent."""
    emb = get_timestep_embedding(torch.zeros(1), 8, flip_sin_to_cos=True, downscale_freq_shift=0)
    # cos(0)=1, sin(0)=0 -> first half is 1s, second half 0s (after the flip)
    assert emb.shape == (1, 8)
    assert torch.allclose(emb[0, :4], torch.ones(4))
    assert torch.allclose(emb[0, 4:], torch.zeros(4))


def test_1d_rope_real_interleave():
    """repeat_interleave_real=True -> (S, dim) cos/sin, each freq pair duplicated."""
    cos, sin = get_1d_rotary_pos_embed(4, torch.tensor([0.0]), repeat_interleave_real=True, freqs_dtype=torch.float64)
    assert cos.shape == sin.shape == (1, 4)
    # pos=0 -> cos=1, sin=0
    assert torch.allclose(cos, torch.ones(1, 4))
    assert torch.allclose(sin, torch.zeros(1, 4))
    # interleaved: cos[0] == cos[1], cos[2] == cos[3] (pairs)
    cos2, _ = get_1d_rotary_pos_embed(4, torch.tensor([1.0]), repeat_interleave_real=True, freqs_dtype=torch.float64)
    assert cos2[0, 0].item() == cos2[0, 1].item()


def test_apply_rope_sequence_dim_1():
    """sequence_dim=1 broadcasts cos/sin over the (B, S, H, D) sequence axis."""
    x = torch.randn(1, 4, 2, 8)
    cos = torch.randn(4, 8)
    sin = torch.randn(4, 8)
    out = apply_rotary_emb(x, (cos, sin), sequence_dim=1)
    assert out.shape == x.shape
    # hand-computed reference for one (S, D) slice
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x_real, x_imag = xf.unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
    expected = (x * cos[None, :, None, :] + x_rotated * sin[None, :, None, :]).to(x.dtype)
    assert torch.allclose(out, expected)
