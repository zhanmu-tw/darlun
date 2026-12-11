"""T1 oracle test: our Qwen-Image-2.1 VAE vs diffusers — bit-exact (DESIGN.md §4.5).

Tiny random-weight configs on CPU (base_dim=16, z_dim=8, dim_mult=[1,2,2], one
res block per level, 4x spatial compression, 4-channel RGBA I/O like the real
2.1 config). Weights copy 1:1 from diffusers AutoencoderKLQwenImage21
(identity keymap by design — the official Qwen/Qwen-Image-2.1 repo ships
diffusers-format VAE weights).

dim_mult must end in equal adjacent multipliers ([.., 2, 2]) for the residual
architecture: the final (non-downsampling) level's AvgDown3D shortcut has
factor 1, so in_channels % out_channels must be 0 — the real config's
dim_mult=[1,2,4,8,8] satisfies this via its trailing 8,8. [1,2] would not.

Covers: encode posterior mode + sampled noise, decode (incl. [-1,1] clamp),
full reconstruction round-trip, keymap identity, the is_residual=False
non-residual branch, the temperal_downsample=[True] image path (time_conv
modules exist but are never invoked for T=1), and from_config_dict against
the REAL Qwen/Qwen-Image-2.1 vae/config.json (meta-device construction;
parameter key set/shapes spot-checked against the real checkpoint header).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from darlun.engine.models.vae.qwen_image21_vae import QwenImage21VAE  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# 4x spatial compression (2 downsample levels) -> 32x32 image maps to 8x8 latents.
# in/out channels are 4 (RGBA) — the real 2.1 config's convention.
TINY = dict(
    base_dim=16,
    decoder_base_dim=None,  # exercises the None -> base_dim path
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

# Same shape knobs, temporal flags on: exercises downsample3d/upsample3d modes
# (time_conv built but unused for T=1) and the DupUp3D first_chunk frame drop.
TINY_3D = {**TINY, "temperal_downsample": [True, True]}

# Non-residual decoder/encoder branch (1.0-style blocks).
TINY_PLAIN = {**TINY, "is_residual": False}


@pytest.fixture(scope="module")
def pair():
    from diffusers import AutoencoderKLQwenImage21

    ref = AutoencoderKLQwenImage21(**TINY).eval()
    ours = QwenImage21VAE(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    return ref, ours


@pytest.fixture(scope="module")
def pair_3d():
    from diffusers import AutoencoderKLQwenImage21

    ref = AutoencoderKLQwenImage21(**TINY_3D).eval()
    ours = QwenImage21VAE(**TINY_3D).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    return ref, ours


@pytest.fixture(scope="module")
def pair_plain():
    from diffusers import AutoencoderKLQwenImage21

    ref = AutoencoderKLQwenImage21(**TINY_PLAIN).eval()
    ours = QwenImage21VAE(**TINY_PLAIN).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    return ref, ours


def _sdpa():
    return torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH])


def test_keymap_identity(pair):
    """Identity keymap: official vae/diffusion_pytorch_model.safetensors loads with zero remapping."""
    ref, ours = pair
    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())


def test_encode_mode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 4, 1, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.encode(x).latent_dist.mode()
        our_out = ours.encode(x).mode()
    assert ref_out.shape == our_out.shape == (1, 8, 1, 8, 8)
    assert_bit_exact({"latents": ref_out}, {"latents": our_out}, context="T1 VAE2.1 encode mode")


def test_encode_sample_bit_exact(pair):
    """Sampled posterior with matched generators — exercises std/logvar path."""
    ref, ours = pair
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 4, 1, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_post = ref.encode(x).latent_dist
        our_post = ours.encode(x)
        g_ref = torch.Generator().manual_seed(3)
        g_our = torch.Generator().manual_seed(3)
        ref_out = ref_post.sample(generator=g_ref)
        our_out = our_post.sample(generator=g_our)
    assert_bit_exact({"latents": ref_out}, {"latents": our_out}, context="T1 VAE2.1 encode sample")


def test_decode_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, 8, 1, 8, 8, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref.decode(z).sample
        our_out = ours.decode(z)
    assert ref_out.shape == our_out.shape == (1, 4, 1, 32, 32)
    # clamp sanity: outputs within [-1, 1]
    assert our_out.abs().max().item() <= 1.0
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 VAE2.1 decode")


def test_decode_clamp_actually_clips(pair):
    """Feeding large latents must produce clamped output (diffusers _decode clamps)."""
    _, ours = pair
    z = torch.full((1, 8, 1, 8, 8), 50.0)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        out = ours.decode(z)
    assert out.abs().max().item() <= 1.0


def test_forward_roundtrip_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(2)
    x = torch.randn(2, 4, 1, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(x, sample_posterior=False).sample
        our_out = ours(x, sample_posterior=False)
    assert_bit_exact({"pixels": ref_out}, {"pixels": our_out}, context="T1 VAE2.1 roundtrip")


def test_temporal_downsample_image_path_bit_exact(pair_3d):
    """temperal_downsample=[True] on the T=1 image path must still match diffusers.

    The AvgDown3D shortcut causal-pads a zero frame and halves (oracle
    behavior — mirrored exactly); downsample3d/upsample3d Resample modes only
    differ from their 2D counterparts by an unused time_conv.
    """
    ref, ours = pair_3d
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, 4, 1, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_enc = ref.encode(x).latent_dist.mode()
        our_enc = ours.encode(x).mode()
        z = torch.randn(1, 8, 1, 8, 8, generator=torch.Generator().manual_seed(5))
        ref_dec = ref.decode(z).sample
        our_dec = ours.decode(z)
    assert_bit_exact({"latents": ref_enc}, {"latents": our_enc}, context="T1 VAE2.1 encode [True]")
    assert_bit_exact({"pixels": ref_dec}, {"pixels": our_dec}, context="T1 VAE2.1 decode [True]")


def test_non_residual_branch_bit_exact(pair_plain):
    """is_residual=False branch (plain resnets + UpBlock upsamplers)."""
    ref, ours = pair_plain
    g = torch.Generator().manual_seed(6)
    x = torch.randn(1, 4, 1, 32, 32, generator=g)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_enc = ref.encode(x).latent_dist.mode()
        our_enc = ours.encode(x).mode()
        z = torch.randn(1, 8, 1, 8, 8, generator=torch.Generator().manual_seed(7))
        ref_dec = ref.decode(z).sample
        our_dec = ours.decode(z)
    assert_bit_exact({"latents": ref_enc}, {"latents": our_enc}, context="T1 VAE2.1 encode plain")
    assert_bit_exact({"pixels": ref_dec}, {"pixels": our_dec}, context="T1 VAE2.1 decode plain")


def test_rejects_video_shape(pair):
    """M0 image path: T != 1 must raise (video cache lands with video support)."""
    _, ours = pair
    with pytest.raises(ValueError, match="expects"):
        ours.encode(torch.randn(1, 4, 4, 32, 32))
    with pytest.raises(ValueError, match="expects"):
        ours.decode(torch.randn(1, 8, 4, 8, 8))


def test_rejects_patch_size():
    with pytest.raises(NotImplementedError, match="patch_size"):
        QwenImage21VAE(patch_size=2)


# ---------------------------------------------------------------------------
# REAL config (Qwen/Qwen-Image-2.1 vae/config.json) — meta-device construction
# ---------------------------------------------------------------------------

# Fetched from Qwen/Qwen-Image-2.1 vae/config.json (diffusers _class_name
# AutoencoderKLQwenImage21). latents_mean/std are the 64-value z_dim=64
# normalization constants, hardcoded verbatim so the test stays offline.
REAL_CONFIG = dict(
    attn_scales=[],
    base_dim=96,
    decoder_base_dim=144,
    dim_mult=[1, 2, 4, 8, 8],
    dropout=0.0,
    in_channels=4,
    is_residual=True,
    latents_mean=[
        0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
        1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
        2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
        -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
        -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
        -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
        -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
        0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
    ],
    latents_std=[
        3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791,
        3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
        3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
        3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
        3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
        3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
        3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959,
        3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
    ],
    num_res_blocks=2,
    out_channels=4,
    patch_size=None,
    scale_factor_spatial=16,
    scale_factor_temporal=8,
    temperal_downsample=[False, True, True, True],
    z_dim=64,
)


def test_real_config_meta_keymap_and_shapes():
    """from_config_dict on the REAL config must reproduce the real checkpoint's tree.

    Shapes below were verified against the safetensors header of
    Qwen/Qwen-Image-2.1 vae/diffusion_pytorch_model.safetensors (238 tensors,
    exact key-set and shape match with the diffusers module tree).
    """
    from diffusers import AutoencoderKLQwenImage21

    with torch.device("meta"):
        ours = QwenImage21VAE.from_config_dict(REAL_CONFIG)
        ref = AutoencoderKLQwenImage21(**REAL_CONFIG)

    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())
    sd = ours.state_dict()
    assert len(sd) == 238  # exact tensor count of the real checkpoint

    # spot-checks across encoder levels, residual shortcuts, convs, norms.
    # NOTE: decoder dims are [1152, 1152, 1152, 576, 288, 144] — the
    # [dim_mult[-1]] + dim_mult[::-1] prefix duplicates the trailing 8, so
    # there are 5 up blocks (the last one has no upsampler/shortcut).
    expected_shapes = {
        "encoder.conv_in.weight": (96, 4, 3, 3),  # RGBA input, 2D kernel
        "encoder.conv_out.weight": (128, 768, 3, 3),  # z_dim*2 from widest level 96*8
        "quant_conv.weight": (128, 128, 1, 1),
        "post_quant_conv.weight": (64, 64, 1, 1),
        "decoder.conv_in.weight": (1152, 64, 3, 3),  # decoder_base_dim 144 * 8
        "decoder.conv_out.weight": (4, 144, 3, 3),  # RGBA output
        "encoder.down_blocks.0.resnets.0.norm1.gamma": (96, 1, 1, 1),  # images=False variant
        "encoder.down_blocks.1.downsampler.time_conv.weight": (192, 192, 1, 1),  # downsample3d, unused on image path
        "encoder.down_blocks.3.downsampler.time_conv.weight": (768, 768, 1, 1),
        "encoder.mid_block.attentions.0.norm.gamma": (768, 1, 1),  # images=True variant
        "encoder.norm_out.gamma": (768, 1, 1, 1),
        "decoder.up_blocks.0.upsampler.time_conv.weight": (2304, 1152, 1, 1),  # upsample3d, dim*2
        "decoder.up_blocks.0.upsampler.resample.1.weight": (1152, 1152, 3, 3),  # upsample_out_dim=out_dim
        "decoder.up_blocks.2.upsampler.time_conv.weight": (1152, 576, 1, 1),
        "decoder.up_blocks.3.upsampler.resample.1.weight": (288, 288, 3, 3),  # last temporal=False level
        "decoder.up_blocks.4.resnets.0.conv1.weight": (144, 288, 3, 3),  # final level: no upsampler/shortcut
        "decoder.norm_out.gamma": (144, 1, 1, 1),
    }
    for key, shape in expected_shapes.items():
        assert key in sd, f"missing {key}"
        assert tuple(sd[key].shape) == shape, f"{key}: {tuple(sd[key].shape)} != {shape}"
    # the final up block carries no upsampler keys at all
    assert not any(k.startswith("decoder.up_blocks.4.upsampler") for k in sd)

    # real-config attributes
    assert ours.spatial_compression_ratio == 16
    assert ours.scale_factor_temporal == 8
    assert ours.latents_mean == REAL_CONFIG["latents_mean"]
    assert ours.latents_std == REAL_CONFIG["latents_std"]
    assert len(ours.latents_mean) == len(ours.latents_std) == ours.z_dim == 64


def test_tiled_decode_matches_full_decode():
    """Tiled decode (overlapping tiles + blending) approximates the single-pass
    decode — it bounds activation memory without materially changing output."""
    from darlun.engine.models.vae.qwen_image21_vae import QwenImage21VAE

    vae = QwenImage21VAE(**TINY).eval()
    g = torch.Generator().manual_seed(1)
    # 72x72 latent (compression 4 -> 288x288 image); standard-proportioned
    # tiles: 16-latent tile, 12-latent stride, 4-latent (16 px) blend overlap
    z = torch.randn(1, TINY["z_dim"], 1, 72, 72, generator=g)

    full = vae.decode(z)  # tiling disabled -> single pass
    vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64,
                      tile_sample_stride_height=48, tile_sample_stride_width=48)
    tiled = vae.decode(z)  # tile_latent_min=16, stride=12 -> 5x5 tiles, blended

    assert tiled.shape == full.shape == (1, 4, 1, 288, 288)
    assert torch.isfinite(tiled).all()
    # random weights + a tiny VAE whose receptive field is comparable to the
    # tile size make boundary effects visible everywhere, so assert structural
    # agreement (high correlation) rather than a tight max-diff; a gross
    # stitching bug (wrong order/crop) would collapse the correlation.
    corr = torch.corrcoef(torch.stack([full.flatten(), tiled.flatten()]))[0, 1].item()
    assert corr > 0.9, f"tiled/full correlation {corr:.4f} too low (stitching bug?)"
