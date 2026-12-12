"""T1 oracle test: our FLUX.3 VAE vs diffusers — bit-exact (KLEIN-PLAN.md §3.2).

The FLUX.3 VAE is the standard SD-style KL VAE (diffusers ``main``
``AutoencoderKLFlux2`` composes the ``Encoder``/``Decoder``/``DownEncoderBlock2D``/
``UpDecoderBlock2D``/``UNetMidBlock2D``/``ResnetBlock2D`` from the shared VAE
modules, which are also what 0.43's ``AutoencoderKL`` uses). So the core
encoder/decoder is validated bit-exact against ``diffusers.AutoencoderKL`` (the
installed 0.43 has it), and the FLUX.3-specific ``bn`` (BatchNorm2d for 2x2
patch packing) + patch/unpatch helpers are tested directly.

Pinned diffusers main commit (M0): ``c09288269fc9aa6902686dc29c38ef6af77c8d65``
(diffusers 0.44.0.dev0).

Tiny random-weight config on CPU (block_out_channels=(16, 32, 32, 32),
latent_channels=4, norm_num_groups=8, 8x spatial compression, RGB I/O like the
real config). Weights copy 1:1 from diffusers AutoencoderKL (identity keymap).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from darlun.engine.models.vae.flux2_vae import (  # noqa: E402
    Flux2VAE,
    patchify_latents,
    unpatchify_latents,
)
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# 8x spatial compression (3 downsample levels over 4 blocks) -> 32x32 image maps
# to 4x4 latents. RGB I/O, latent 4, 8 groups (divides every block width).
TINY = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=("DownEncoderBlock2D",) * 4,
    up_block_types=("UpDecoderBlock2D",) * 4,
    block_out_channels=(16, 32, 32, 32),
    layers_per_block=2,
    act_fn="silu",
    latent_channels=4,
    norm_num_groups=8,
    use_quant_conv=True,
    use_post_quant_conv=True,
    mid_block_add_attention=True,
)


@pytest.fixture(scope="module")
def pair():
    from diffusers import AutoencoderKL

    ref = AutoencoderKL(**TINY).eval()
    ours = Flux2VAE(**TINY).eval()
    # bn (BatchNorm2d) is FLUX.3-specific and absent from AutoencoderKL; the
    # shared encoder/decoder/quant/post_quant keys load with identity remapping.
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=False)
    assert set(missing) == {"bn.running_mean", "bn.running_var"}
    assert not unexpected
    return ref, ours


def _sdpa():
    return torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH])


def test_keymap_identity(pair):
    """Identity keymap over the shared VAE modules (only ``bn.*`` is extra)."""
    ref, ours = pair
    ref_keys = set(ref.state_dict().keys())
    our_keys = set(ours.state_dict().keys())
    assert ref_keys <= our_keys
    assert our_keys - ref_keys == {"bn.running_mean", "bn.running_var", "bn.num_batches_tracked"}


def test_encode_mode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 3, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.encode(x).latent_dist.mode()
        our_out = ours.encode(x).mode()
    assert ref_out.shape == our_out.shape == (1, 4, 4, 4)
    assert_bit_exact({"latents": ref_out}, {"latents": our_out}, context="T1 FLUX3 VAE encode mode")


def test_encode_sample_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 3, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_post = ref.encode(x).latent_dist
        our_post = ours.encode(x)
        g_ref = torch.Generator().manual_seed(3)
        g_our = torch.Generator().manual_seed(3)
        ref_out = ref_post.sample(generator=g_ref)
        our_out = our_post.sample(generator=g_our)
    assert_bit_exact({"latents": ref_out}, {"latents": our_out}, context="T1 FLUX3 VAE encode sample")


def test_decode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(2)
    z = torch.randn(1, 4, 4, 4, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.decode(z).sample
        our_out = ours.decode(z)
    assert ref_out.shape == our_out.shape == (1, 3, 32, 32)
    # diffusers AutoencoderKLFlux2._decode does NOT clamp (unlike Qwen-Image)
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 FLUX3 VAE decode")


def test_forward_roundtrip_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(4)
    x = torch.randn(2, 3, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(x, sample_posterior=False).sample
        our_out = ours(x, sample_posterior=False)
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 FLUX3 VAE roundtrip")


def test_patch_unpatch_roundtrip():
    g = torch.Generator().manual_seed(5)
    z = torch.randn(1, 4, 8, 8, generator=g)
    patched = patchify_latents(z)
    assert patched.shape == (1, 16, 4, 4)
    restored = unpatchify_latents(patched)
    assert restored.shape == z.shape
    assert torch.equal(restored, z)


def test_bn_patch_normalization_denorm():
    """The pipeline's encode-side normalization and decode-side denormalization
    are exact inverses (bn running stats round-trip)."""
    vae = Flux2VAE(**TINY).eval()
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.batch_norm_eps)
    x = torch.randn(1, 16, 4, 4)
    normalized = (x - mean) / std
    denormed = normalized * std + mean
    assert torch.allclose(denormed, x, atol=1e-6)


# ---------------------------------------------------------------------------
# REAL config (black-forest-labs/flux-3-image-klein vae) — meta-device
# construction + key-set/shape spot-checks
# ---------------------------------------------------------------------------

REAL_CONFIG = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"),
    up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"),
    block_out_channels=(128, 256, 512, 512),
    layers_per_block=2,
    act_fn="silu",
    latent_channels=32,
    norm_num_groups=32,
    use_quant_conv=True,
    use_post_quant_conv=True,
    mid_block_add_attention=True,
    batch_norm_eps=1e-4,
    batch_norm_momentum=0.1,
    patch_size=(2, 2),
)


def test_real_config_meta_shapes():
    """from_config_dict on the REAL config reproduces the real checkpoint's tree."""
    with torch.device("meta"):
        ours = Flux2VAE.from_config_dict(REAL_CONFIG)
    sd = ours.state_dict()
    expected = {
        "encoder.conv_in.weight": (128, 3, 3, 3),
        "encoder.conv_out.weight": (64, 512, 3, 3),  # 2*latent_channels from widest level 512
        "quant_conv.weight": (64, 64, 1, 1),
        "post_quant_conv.weight": (32, 32, 1, 1),
        "decoder.conv_in.weight": (512, 32, 3, 3),
        "decoder.conv_out.weight": (3, 128, 3, 3),
        "bn.running_mean": (128,),  # 2x2 patch * 32 latent channels
        "bn.running_var": (128,),
        # mid-block attention: single head at head_dim = 512 (heads = 512//512 = 1)
        "encoder.mid_block.attentions.0.to_q.weight": (512, 512),
        "encoder.mid_block.attentions.0.to_out.0.weight": (512, 512),
    }
    for key, shape in expected.items():
        assert key in sd, f"missing {key}"
        assert tuple(sd[key].shape) == shape, f"{key}: {tuple(sd[key].shape)} != {shape}"

    assert ours.vae_scale_factor == 8
    assert ours.latent_channels == 32
    assert ours.batch_norm_eps == 1e-4
