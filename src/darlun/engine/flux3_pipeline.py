"""FLUX.3 Image Klein pipeline — our engine components (KLEIN-PLAN.md §3.5).

Mirrors diffusers ``main`` ``Flux3DistilledModularPipeline`` (the step-distilled
klein checkpoint, 16 steps, no CFG) and the base ``Flux3ModularPipeline`` (50
steps + CFG) for batch size 1, TEXT-TO-IMAGE first (image-to-image with
reference tokens lands later — the transformer already supports
``image_cond_*``, proven bit-exact in the T1 oracle tests).

Recipe (diffusers modular_pipelines/flux3/{before_denoise,denoise,decoders}.py):

  prompt -> Qwen3-VL chat template -> text encoder (8-layer hidden-state stack,
  right-padded to a multiple of 80) -> prompt_embeds (B, S, 20480) + txt_ids
  (S, 4) -> packed noise (B, 128, h/16, w/16) + img_ids (h/16*w/16, 4) ->
  schedule (constant shift 6.93, no terminal stretch) -> denoise loop (velocity
  in [0,1] flow timestep; the distilled flow-map also passes target_timestep) ->
  unpack -> BN denorm -> unpatchify -> VAE decode -> postprocess.

Seeding contract: ``seed`` creates a CPU generator; noise is drawn on CPU in
float32 and moved to the device (diffusers ``randn_tensor`` CPU-generator path),
so identical seeds are reproducible across machines.

No prompt upsampler in this port (that is a separate Qwen3.5 model the modular
pipeline runs *before* the text encoder); it lands with the edit/layout
milestones. The text encoder is the Qwen3-VL text tower only (no vision, no
lm_head), matching the repo's "own the model math" principle.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import torch

from darlun.engine.models.sampler.flux3_schedule import Flux3Schedule

logger = logging.getLogger("darlun.engine")


def _prepare_image_ids(height: int, width: int, image_rope_scale: float, l_coord: int = 0) -> torch.Tensor:
    """4D position ids (t, h, w, l) of shape (height*width, 4) for an image token
    grid: t=0, H/W axes scaled by ``image_rope_scale`` (0.5), constant ``l`` (0
    for the generated image, negative for references)."""
    t = torch.arange(1)
    h = torch.arange(height)
    w = torch.arange(width)
    l = torch.tensor([l_coord])
    ids = torch.cartesian_prod(t, h, w, l).to(dtype=torch.float32)
    ids[:, 1:3] = ids[:, 1:3] * image_rope_scale
    return ids


def _prepare_text_ids(x: torch.Tensor) -> torch.Tensor:
    """4D position ids (t, h, w, l) of shape (seq_len, 4) for text tokens; text
    advances along the L axis (t=h=w=0)."""
    seq_len = x.shape[1]
    t = torch.arange(1)
    h = torch.arange(1)
    w = torch.arange(1)
    seq_l = torch.arange(seq_len)
    return torch.cartesian_prod(t, h, w, seq_l).to(dtype=torch.float32)


class DarlunFlux3Pipeline:
    """End-to-end FLUX.3 T2I pipeline over our engine's model modules."""

    # image H/W position ids are scaled by this factor (the training recipe)
    IMAGE_ROPE_SCALE = 0.5

    def __init__(
        self,
        transformer,
        text_encoder,
        vae,
        schedule: Flux3Schedule | None = None,
        device: str | torch.device = "cpu",
        flow_map: bool = True,
    ):
        self.transformer = transformer
        self.text_encoder = text_encoder  # Flux3TextEncoder (wraps the Qwen3-VL tower)
        self.vae = vae
        self.schedule = schedule if schedule is not None else Flux3Schedule()
        self.device = torch.device(device)
        self.flow_map = flow_map

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        vram_budget_gb: float = 8.0,
        ram_budget_gb: float = 8.0,
        stream: bool = True,
        token: str | bool | None = None,
    ) -> "DarlunFlux3Pipeline":
        """Assemble from a FLUX.3 single-file modular checkpoint directory.

        Expects ``model.safetensors`` + ``config.json`` + ``manifest.json`` (the
        diffusers ``ModularPipeline`` format) plus the Qwen3-VL-4B text encoder
        and processor (referenced by the manifest). ``token`` enables the gated
        download path (FLUX.3 is behind a HF license gate).
        """
        from darlun.engine import loader

        model_dir = Path(model_dir)
        device = torch.device(device)
        ram_budget_bytes = int(ram_budget_gb * 1e9)
        vram_budget_bytes = int(vram_budget_gb * 1e9)

        transformer = loader.load_flux3_transformer(
            model_dir,
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes,
            vram_budget_bytes=vram_budget_bytes, stream=stream,
        )
        text_encoder = loader.load_flux3_text_encoder(
            model_dir,
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes, stream=stream,
        )
        vae = loader.load_flux3_vae(model_dir, device=device, dtype=dtype)

        schedule = Flux3Schedule()  # constant shift 6.93
        pipe = cls(transformer, text_encoder, vae, schedule=schedule, device=device,
                   flow_map=transformer.flow_map)
        return pipe

    # -- postprocess -----------------------------------------------------------

    @staticmethod
    def _to_pil(image: torch.Tensor) -> list:
        """(B, 3, H, W) float [-1,1] RGB -> list[PIL.Image] (RGB uint8)."""
        from PIL import Image

        images = (image * 0.5 + 0.5).clamp(0, 1)
        images = images.permute(0, 2, 3, 1).float().cpu().numpy()
        images = (images * 255).round().astype("uint8")
        return [Image.fromarray(img) for img in images]

    # -- main entry (T2I) -------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 16,
        seed: int | None = None,
        output_type: Literal["pt", "pil"] = "pt",
        progress_cb=None,
    ) -> torch.Tensor | list:
        """Text-to-image. ``output_type='pt'``: raw decoded tensor (B, 3, H, W)
        in [-1, 1] (RGB). ``'pil'``: list of RGB PIL images.

        ``progress_cb(phase, step, total)`` reports coarse progress (encoding /
        denoising / decoding).
        """
        multiple_of = self.vae.vae_scale_factor * 2  # VAE downsample x 2x2 patch (16)
        if height % multiple_of != 0 or width % multiple_of != 0:
            raise ValueError(f"height/width must be divisible by {multiple_of}; got {height}x{width}")
        device = self.device

        # 1. text embeds (the compute dtype follows the transformer)
        enc_dtype = next(self.transformer.parameters()).dtype
        if progress_cb:
            progress_cb("encoding", 0, 1)
        prompt_embeds = self.text_encoder.encode_prompt(prompt).to(device=device, dtype=enc_dtype)
        txt_ids = _prepare_text_ids(prompt_embeds).to(device)

        # 2. initial latents: packed noise in token space, CPU-generator (repro)
        num_channels_latents = self.transformer.in_channels
        latent_height = height // multiple_of
        latent_width = width // multiple_of
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        latents = torch.randn(
            (1, num_channels_latents, latent_height, latent_width),
            generator=generator, device="cpu", dtype=torch.float32,
        ).to(device=device, dtype=enc_dtype)
        latents = latents.flatten(2).transpose(1, 2)  # (1, seq, 128)
        img_ids = _prepare_image_ids(latent_height, latent_width, self.IMAGE_ROPE_SCALE).to(device)

        # 3. schedule (constant shift 6.93)
        timesteps, sigmas = self.schedule.set_timesteps(num_inference_steps, device=device)

        # 4. denoise loop
        batch_size = latents.shape[0]
        for i in range(num_inference_steps):
            if progress_cb:
                progress_cb("denoising", i, num_inference_steps)
            t = timesteps[i]
            timestep = (t / 1000).expand(batch_size).to(latents.dtype)
            if self.flow_map:
                next_t = timesteps[i + 1] if i + 1 < len(timesteps) else torch.zeros_like(t)
                target_timestep = (next_t / 1000).expand(batch_size).to(latents.dtype)
            else:
                target_timestep = None
            velocity = self.transformer(
                hidden_states=latents,
                encoder_hidden_states=prompt_embeds,
                timestep=timestep,
                img_ids=img_ids,
                txt_ids=txt_ids,
                target_timestep=target_timestep,
            )
            latents = self.schedule.step(velocity, latents, sigmas[i], sigmas[i + 1])

        # 5. unpack -> BN denorm -> unpatchify -> decode
        if progress_cb:
            progress_cb("decoding", 1, 1)
        batch_size, _, num_channels = latents.shape
        latents = latents.view(batch_size, latent_height, latent_width, num_channels).permute(0, 3, 1, 2)

        from darlun.engine.models.vae.flux2_vae import unpatchify_latents

        vae_dtype = next(self.vae.parameters()).dtype
        bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.batch_norm_eps).to(
            latents.device, latents.dtype
        )
        latents = latents * bn_std + bn_mean
        latents = unpatchify_latents(latents)
        image = self.vae.decode(latents.to(vae_dtype))

        if output_type == "pt":
            return image
        return self._to_pil(image)
