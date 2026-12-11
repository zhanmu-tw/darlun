"""T1 oracle test: our Qwen-Image VAE vs diffusers — bit-exact (DESIGN.md §4.5).

Tiny random-weight config on CPU (base_dim=16, z_dim=4, dim_mult=[1,2],
single res block per level, 2x spatial compression). Weights copy 1:1 from
diffusers AutoencoderKLQwenImage (identity keymap by design — the official
Qwen/Qwen-Image repo ships diffusers-format VAE weights).

Covers: encode posterior mode, decode (incl. [-1,1] clamp), full
reconstruction round-trip, and keymap identity.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from darlun.engine.models.vae.qwen_image_vae import QwenImageVAE  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

TINY = dict(
    base_dim=16,
    z_dim=4,
    dim_mult=[1, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False],
    dropout=0.0,
    input_channels=3,
    latents_mean=[0.0] * 4,
    latents_std=[1.0] * 4,
)
# compression = 2**len([False]) = 2 -> 16x16 image maps to 8x8 latents


@pytest.fixture(scope="module")
def pair():
    from diffusers import AutoencoderKLQwenImage

    ref = AutoencoderKLQwenImage(**TINY).eval()
    ours = QwenImageVAE(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    return ref, ours


def test_keymap_identity(pair):
    """Identity keymap: official vae/diffusion_pytorch_model.safetensors loads with zero remapping."""
    ref, ours = pair
    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())


def test_encode_mode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, 1, 16, 16, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.encode(x).latent_dist.mode()
        our_out = ours.encode(x).mode()
    assert ref_out.shape == our_out.shape == (1, 4, 1, 8, 8)
    assert_bit_exact({"latents": ref_out}, {"latents": our_out}, context="T1 VAE encode mode")


def test_decode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, 4, 1, 8, 8, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.decode(z).sample
        our_out = ours.decode(z)
    assert ref_out.shape == our_out.shape == (1, 3, 1, 16, 16)
    # clamp sanity: outputs within [-1, 1]
    assert our_out.abs().max().item() <= 1.0
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 VAE decode")


def test_decode_clamp_actually_clips(pair):
    """Feeding large latents must produce clamped output (diffusers _decode clamps)."""
    _, ours = pair
    z = torch.full((1, 4, 1, 8, 8), 50.0)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        out = ours.decode(z)
    assert out.abs().max().item() <= 1.0


def test_forward_roundtrip_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 3, 1, 16, 16, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(x, sample_posterior=False).sample
        our_out = ours(x, sample_posterior=False)
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 VAE roundtrip")


def test_rejects_video_shape(pair):
    """M0 image path: T != 1 must raise (video cache lands with video support)."""
    _, ours = pair
    with pytest.raises(ValueError, match="expects"):
        ours.encode(torch.randn(1, 3, 4, 16, 16))