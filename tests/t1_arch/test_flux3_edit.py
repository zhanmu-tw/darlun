"""T1 oracle test: FLUX.3 image-to-image (edit) — ours vs diffusers, bit-exact.

Covers the edit path end to end on tiny random-weight components aligned so
the pieces fit:
  VAE latent 4, compression 8  -> patchified 16-ch tokens (== transformer
  in_channels/cond_in_channels 16); token grid 16px (8 VAE x 2 patch).
  transformer joint_attention_dim 64 == stub text-encoder embed width.

Ground truth (all from the installed diffusers):
  * ``Flux3ImageProcessor`` (modular_pipelines/flux3/image_processor) — the
    reference preprocessing (fill/crop, canvas, reflect pad, crop-back) our
    ``engine/image_utils.py`` ports.
  * ``Flux3VaeEncoderStep`` math (VAE encode -> patchify -> BN
    norm) and ``_prepare_image_ids`` (negative-L reference position ids).
  * ``Flux3DistilledLoopDenoiser`` + ``FlowMatchEulerDiscreteScheduler`` (the
    oracle loop) — our shared ``_denoise`` must match it step for step.
  * the decode-step math (view/permute -> BN denorm -> unpatchify -> VAE).

The text encoder is bypassed with a fixed embeds tensor on both sides (the
multi-depth Qwen3-VL extraction is verified separately; FLUX.3 edit conditions
on references through the VAE, NOT the text encoder).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")
PILImage = pytest.importorskip("PIL.Image", reason="reference-image inputs")

if not hasattr(diffusers, "Flux3Transformer2DModel"):
    pytest.skip("Flux3Transformer2DModel requires diffusers main (pinned M0 commit)", allow_module_level=True)

from darlun.engine import image_utils  # noqa: E402
from darlun.engine.flux3_pipeline import DarlunFlux3Pipeline  # noqa: E402
from darlun.engine.models.flux.transformer import Flux3Transformer  # noqa: E402
from darlun.engine.models.sampler.flux3_schedule import Flux3Schedule  # noqa: E402
from darlun.engine.models.vae.flux2_vae import Flux2VAE  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# 8x spatial compression, latent 4 -> patchified (B, 16, h/2, w/2): 16-token channels
VAE_TINY = dict(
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
    batch_norm_eps=1e-4,
)
# 2 heads x head_dim 16 -> inner 32; RoPE axes (4,4,4,4) == head_dim; 16-ch tokens
TRANSFORMER_TINY = dict(
    in_channels=16,
    cond_in_channels=16,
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
TXT_SEQ = 24
SEED = 3
STEPS = 4
IMAGE_PX = 32  # -> latent 4x4 -> patch 2x2 -> 4 reference tokens (16 ch)


class StubTextEncoder:
    """Fixed multi-depth embeds (the edit path conditions on references via
    the VAE; the TE itself is verified separately). ``model`` satisfies the
    onload/offload parameter walk."""

    def __init__(self, embeds: torch.Tensor):
        import torch.nn as nn

        self.model = nn.Module()  # zero parameters: onload/offload are no-ops
        self.embeds = embeds

    def encode_prompt(self, prompt: str) -> torch.Tensor:
        return self.embeds


def _oracle_helpers():
    from diffusers.modular_pipelines.flux3.before_denoise import _prepare_image_ids
    from diffusers.modular_pipelines.flux3.encoders import Flux3VaeEncoderStep
    from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor

    return _prepare_image_ids, Flux3VaeEncoderStep, Flux3ImageProcessor


@pytest.fixture(scope="module")
def pair():
    from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel

    ref_vae = AutoencoderKLFlux2(**VAE_TINY).eval()
    ours_vae = Flux2VAE(**VAE_TINY).eval()
    ours_vae.load_state_dict(ref_vae.state_dict(), strict=True)
    # non-trivial BN stats (the defaults mean/0 var/1 would not exercise the
    # normalize/denorm math) — set BEFORE copying to the oracle side
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        ours_vae.bn.running_mean.copy_(torch.randn(16, generator=g) * 0.3)
        ours_vae.bn.running_var.copy_(torch.rand(16, generator=g) * 1.5 + 0.5)
    ref_vae.bn.load_state_dict(ours_vae.bn.state_dict(), strict=True)

    ref_tf = Flux3Transformer2DModel(**TRANSFORMER_TINY).eval()
    ours_tf = Flux3Transformer(**TRANSFORMER_TINY).eval()
    ours_tf.load_state_dict(ref_tf.state_dict(), strict=True)

    g2 = torch.Generator().manual_seed(1)
    embeds = torch.randn(1, TXT_SEQ, 64, generator=g2)
    return {"ref_vae": ref_vae, "ref_tf": ref_tf, "ours_vae": ours_vae,
            "ours_tf": ours_tf, "embeds": embeds}


def _ours_pipeline(pair):
    return DarlunFlux3Pipeline(
        pair["ours_tf"], StubTextEncoder(pair["embeds"]), pair["ours_vae"],
        schedule=Flux3Schedule(), device="cpu", flow_map=True,
    )


def _random_pil(w: int, h: int, seed: int, mode: str = "RGB"):
    g = np.random.default_rng(seed)
    if mode == "L":
        arr = g.integers(0, 256, size=(h, w), dtype=np.uint8)
    else:
        arr = g.integers(0, 256, size=(h, w, len(mode)), dtype=np.uint8)
    return PILImage.fromarray(arr, mode=mode)


# ---------------------------------------------------------------------------
# Preprocessing: our image_utils port vs the oracle Flux3ImageProcessor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "size, mode",
    [
        ((100, 70), "RGB"),   # plain odd size -> canvas pad + crop-back
        ((15, 15), "RGB"),    # below one token -> 'symmetric' mirror pad
        ((4000, 1000), "RGB"),  # over the 4 MP canvas cap -> downscale
        ((96, 64), "RGBA"),   # alpha is dropped (convert to RGB)
        ((32, 32), "L"),      # grayscale -> expand to RGB
    ],
)
def test_preprocess_fill_matches_oracle(size, mode):
    _, _, Flux3ImageProcessor = _oracle_helpers()
    img = _random_pil(*size, seed=7, mode=mode)
    ref_proc = Flux3ImageProcessor(vae_scale_factor=16)
    ref_tensor, ref_kwargs = ref_proc.preprocess(img, resize_mode="fill")
    our_tensors, our_crop = image_utils.preprocess_reference_images([img], "fill")
    assert our_crop == ref_kwargs["reference_crop"]
    (our_tensor,) = our_tensors
    assert our_tensor.shape == ref_tensor.shape
    assert torch.equal(our_tensor, ref_tensor)


def test_preprocess_crop_matches_oracle():
    _, _, Flux3ImageProcessor = _oracle_helpers()
    imgs = [_random_pil(200, 150, seed=11), _random_pil(90, 90, seed=12)]
    ref_proc = Flux3ImageProcessor(vae_scale_factor=16)
    ref_tensor, ref_kwargs = ref_proc.preprocess(imgs, resize_mode="crop")
    our_tensors, our_crop = image_utils.preprocess_reference_images(imgs, "crop")
    assert our_crop is None and ref_kwargs["reference_crop"] is None
    # the oracle stacks the batch; ours keeps one (1,3,H,W) per reference
    ours = torch.cat(our_tensors, dim=0)
    assert ours.shape == ref_tensor.shape
    assert torch.equal(ours, ref_tensor)


def test_preprocess_crop_downsizes_oversized_references():
    _, _, Flux3ImageProcessor = _oracle_helpers()
    imgs = [_random_pil(2400, 1600, seed=13)]  # 3.84 MP > the 1 MP crop cap
    ref_proc = Flux3ImageProcessor(vae_scale_factor=16)
    ref_tensor, _ = ref_proc.preprocess(imgs, resize_mode="crop")
    (our_tensor,), _ = image_utils.preprocess_reference_images(imgs, "crop")
    assert torch.equal(our_tensor, ref_tensor)


# ---------------------------------------------------------------------------
# End-to-end edit: our pipeline.edit() vs the composed oracle recipe
# ---------------------------------------------------------------------------

def _oracle_edit(pair, pil_images, seed, steps, height=None, width=None):
    """Compose the oracle edit path from the diffusers building blocks the
    modular pipeline uses (see module docstring). Returns ((1,3,h,w) in [0,1],
    reference_crop) — the size defaults to the first reference's prepared size
    exactly like ``Flux3ImageCondInputStep`` (pass height/width to override,
    which also disables the crop-back)."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    prepare_image_ids, CondLatentsStep, _ = _oracle_helpers()
    ref_vae, ref_tf, embeds = pair["ref_vae"], pair["ref_tf"], pair["embeds"]
    device = torch.device("cpu")

    # reference preprocessing (oracle processor)
    proc = _oracle_processor()
    resize_mode = "fill" if len(pil_images) == 1 else "crop"
    cond_tensor, kwargs = proc.preprocess(
        pil_images if resize_mode == "crop" else pil_images[0], resize_mode=resize_mode
    )
    reference_crop = kwargs["reference_crop"]
    if height is not None or width is not None:
        reference_crop = None

    # Everything torch runs under the SAME context the pipeline uses (the
    # tests wrap pipe.edit() in no_grad + MATH SDPA; CPU conv/attention
    # kernels differ between scopes, so bit-exactness requires matching them)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        # reference latents: encode -> patchify -> BN norm, one tensor per image
        # (the oracle modular step encodes one (1,3,h,w) reference at a time)
        bn_mean = ref_vae.bn.running_mean.view(1, -1, 1, 1)
        bn_std = torch.sqrt(ref_vae.bn.running_var.view(1, -1, 1, 1) + ref_vae.config.batch_norm_eps)
        image_cond_latents = []
        for index in range(cond_tensor.shape[0]):
            z = ref_vae.encode(cond_tensor[index : index + 1]).latent_dist.mode()
            z = CondLatentsStep._patchify_latents(z)
            image_cond_latents.append((z - bn_mean) / bn_std)

        # reference tokens + ids (negative L per index)
        cond_tokens, cond_ids = [], []
        for index, lat in enumerate(image_cond_latents):
            lh, lw = lat.shape[-2:]
            cond_tokens.append(lat.flatten(2).transpose(1, 2))
            cond_ids.append(prepare_image_ids(lh, lw, 0.5, l_coord=-(1 + index)))
        image_cond_hidden_states = torch.cat(cond_tokens, dim=1)
        image_cond_ids = torch.cat(cond_ids, dim=0)

        # text embeds + ids (the stub TE supplies the same fixed embeds to ours)
        txt_ids = torch.cartesian_prod(
            torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(embeds.shape[1])
        ).to(dtype=torch.float32)

        # generation size defaults to the first reference's prepared latent size
        multiple_of = 16
        cond_h, cond_w = image_cond_latents[0].shape[-2:]
        height = height or cond_h * multiple_of
        width = width or cond_w * multiple_of

        # target noise: same CPU-generator contract as the pipeline
        latent_h, latent_w = height // multiple_of, width // multiple_of
        gen = torch.Generator().manual_seed(seed)
        latents = torch.randn((1, 16, latent_h, latent_w), generator=gen, dtype=torch.float32)
        latents = latents.flatten(2).transpose(1, 2)
        img_ids = prepare_image_ids(latent_h, latent_w, 0.5)

        # schedule: the Flux3 constant-shift grid on the diffusers scheduler
        sched = FlowMatchEulerDiscreteScheduler(shift=Flux3Schedule().shift)
        sigmas_in = np.linspace(1.0, 1 / steps, steps)
        sched.set_timesteps(sigmas=sigmas_in, device=device)
        timesteps = sched.timesteps

        for i, t in enumerate(timesteps):
            next_t = timesteps[i + 1] if i + 1 < len(timesteps) else torch.zeros_like(t)
            timestep = (t / 1000).expand(1)
            target_timestep = (next_t / 1000).expand(1)
            velocity = ref_tf(
                hidden_states=latents,
                encoder_hidden_states=embeds,
                timestep=timestep,
                img_ids=img_ids,
                txt_ids=txt_ids,
                image_cond_hidden_states=image_cond_hidden_states,
                image_cond_ids=image_cond_ids,
                target_timestep=target_timestep,
                return_dict=False,
            )[0]
            latents = sched.step(velocity, t, latents, return_dict=False)[0]

        # decode: view/permute -> BN denorm -> unpatchify -> VAE
        from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep

        bsz, _, ch = latents.shape
        lat = latents.view(bsz, latent_h, latent_w, ch).permute(0, 3, 1, 2)
        lat = lat * bn_std + bn_mean
        lat = Flux3DecodeStep._unpatchify_latents(lat)
        image = ref_vae.decode(lat).sample

    if reference_crop is not None:
        left, top, right, bottom = reference_crop
        image = image[..., top:bottom, left:right]
    return (image * 0.5 + 0.5).clamp(0, 1)


def _oracle_processor():
    from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor

    return Flux3ImageProcessor(vae_scale_factor=16)


def test_edit_single_reference_bit_exact(pair):
    # 32x32 reference -> canvas 64x64 (min-side clamp pads it) -> output is
    # generated at canvas size and cropped back to the source frame
    img = _random_pil(IMAGE_PX, IMAGE_PX, seed=21)
    our_pipe = _ours_pipeline(pair)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        our_out = our_pipe.edit(
            "add blue flowers", [img], seed=SEED, num_inference_steps=STEPS, output_type="pt",
        )
        our_out = (our_out * 0.5 + 0.5).clamp(0, 1)
    ref_out = _oracle_edit(pair, [img], SEED, STEPS)
    assert ref_out.shape == our_out.shape == (1, 3, IMAGE_PX, IMAGE_PX)
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 FLUX3 edit (single reference)")


def test_edit_padded_reference_crops_back(pair):
    # 32x20 -> canvas 64x64 (center pad) -> cropped back to the 32x20 frame
    img = _random_pil(32, 20, seed=22)
    our_pipe = _ours_pipeline(pair)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        our_out = our_pipe.edit(
            "remove the woman", [img], seed=SEED, num_inference_steps=STEPS, output_type="pt",
        )
        our_out = (our_out * 0.5 + 0.5).clamp(0, 1)
    _, kwargs = _oracle_processor().preprocess(img, resize_mode="fill")
    crop = kwargs["reference_crop"]
    assert crop[2] - crop[0] == 32 and crop[3] - crop[1] == 20  # cropped back to the source
    ref_out = _oracle_edit(pair, [img], SEED, STEPS)
    assert our_out.shape == (1, 3, 20, 32)
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 FLUX3 edit (padded reference)")


def test_edit_explicit_size_disables_crop_back(pair):
    # a given size disables the crop-back (oracle Flux3ImageCondInputStep)
    img = _random_pil(32, 20, seed=23)
    our_pipe = _ours_pipeline(pair)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        our_out = our_pipe.edit(
            "make it night", [img], height=32, width=32,
            seed=SEED, num_inference_steps=STEPS, output_type="pt",
        )
        our_out = (our_out * 0.5 + 0.5).clamp(0, 1)
    ref_out = _oracle_edit(pair, [img], SEED, STEPS, height=32, width=32)
    assert our_out.shape == (1, 3, 32, 32)
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 FLUX3 edit (explicit size)")


def test_edit_multi_reference_bit_exact(pair):
    imgs = [_random_pil(32, 32, seed=24), _random_pil(32, 32, seed=25)]
    our_pipe = _ours_pipeline(pair)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        our_out = our_pipe.edit(
            "blend these", imgs, seed=SEED, num_inference_steps=STEPS, output_type="pt",
        )
        our_out = (our_out * 0.5 + 0.5).clamp(0, 1)
    ref_out = _oracle_edit(pair, imgs, SEED, STEPS)
    assert our_out.shape == (1, 3, 32, 32)
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 FLUX3 edit (multi reference)")
