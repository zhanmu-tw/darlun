"""FLUX.3 Image Klein pipeline — our engine components (KLEIN-PLAN.md §3.5).

Mirrors diffusers ``main`` ``Flux3DistilledModularPipeline`` (the step-distilled
klein checkpoint, 16 steps, no CFG) and the base ``Flux3ModularPipeline`` (50
steps + CFG) for batch size 1. TEXT-TO-IMAGE plus IMAGE-TO-IMAGE (``edit``):
reference images are VAE-encoded, patch-packed, BN-normalized, and passed to the
transformer as ``image_cond_*`` tokens with negative-L position ids — the
bit-exact-verified transformer path (T1 ``test_forward_image_cond_bit_exact``).
Reference preprocessing is our own port of ``Flux3ImageProcessor``
(``engine/image_utils.py``, T1-verified bit-exact vs the oracle class).

Recipe (diffusers modular_pipelines/flux3/{before_denoise,denoise,decoders}.py):

  prompt -> Qwen3-VL chat template -> text encoder (8-layer hidden-state stack,
  right-padded to a multiple of 80) -> prompt_embeds (B, S, 20480) + txt_ids
  (S, 4) -> packed noise (B, 128, h/16, w/16) + img_ids (h/16*w/16, 4) ->
  schedule (constant shift 6.93, no terminal stretch) -> denoise loop (velocity
  in [0,1] flow timestep; the distilled flow-map also passes target_timestep) ->
  unpack -> BN denorm -> unpatchify -> VAE decode -> postprocess.

  edit(): each reference PIL image -> preprocess (fill = canvas + reflect pad
  for one image; crop = downsize + shared grid for several) -> VAE encode (fp32,
  mode) -> patchify -> (lat - bn_mean) / bn_std -> cond tokens + cond ids
  (l_coord = -(1 + index)); the output defaults to the reference's canvas (or
  grid) size and is cropped back to the reference box for fill mode.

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
        """Assemble from a FLUX.3 checkpoint directory.

        Accepts both the classic diffusers layout (``transformer/`` + ``vae/`` +
        ``text_encoder/``) and the single-file modular layout (``model.safetensors``
        + ``manifest.json``) — the loader detects which. ``token`` enables the
        gated download path (FLUX.3 is behind a HF license gate).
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
        # the FLUX.3 recipe runs the VAE in fp32 (root config vae.dtype=float32)
        vae = loader.load_flux3_vae(model_dir, device=device, dtype=torch.float32)

        schedule = Flux3Schedule()  # constant shift 6.93
        pipe = cls(transformer, text_encoder, vae, schedule=schedule, device=device,
                   flow_map=transformer.flow_map)
        # free the text encoder's ~8 GB tower at idle (only needed during prompt
        # encoding; _onload_text_encoder re-loads it on demand) — same pattern as
        # the Qwen pipeline, keeps peak VRAM during denoise to the transformer.
        pipe._offload_text_encoder()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return pipe

    # -- text-encoder placement ------------------------------------------------

    def _onload_text_encoder(self):
        """Move the TE's resident (non-meta) params back to the compute device.
        The streamed layers are materialized per-block by the streamer hooks."""
        for p in self.text_encoder.model.parameters():
            if not p.is_meta and p.device.type == "cpu":
                p.data = p.data.to(self.device)

    def _offload_text_encoder(self):
        """Free the TE's resident VRAM (~8 GB tower) after encoding — it is not
        needed again until the next prompt."""
        for p in self.text_encoder.model.parameters():
            if not p.is_meta and p.device.type == "cuda":
                p.data = p.data.detach().cpu()
        streamer = getattr(self.text_encoder.model, "_streamer", None)
        if streamer is not None:
            streamer.release_resident_refs()

    def memory_report(self) -> dict:
        """Engine memory breakdown for the dashboard (VRAM pinned/resident,
        RAM cache, disk I/O) — mirrors the Qwen pipeline's report shape."""
        report = {
            "vram_allocated_bytes": 0,
            "pinned_blocks": 0, "total_blocks": 0,
            "pinned_bytes": 0, "resident_bytes": 0, "streamed_bytes": 0,
            "ram_cache_bytes": 0, "ram_cache_budget": 0,
            "ram_hits": 0, "ram_misses": 0, "bytes_read": 0,
        }
        if torch.cuda.is_available():
            report["vram_allocated_bytes"] = torch.cuda.memory_allocated()
        streamer = getattr(self.transformer, "_streamer", None)
        if streamer is not None:
            report["pinned_blocks"] = getattr(streamer, "pin_blocks", 0)
            report["total_blocks"] = report["pinned_blocks"] + len(getattr(streamer, "_specs", {}))
            report["pinned_bytes"] = streamer.pinned_param_bytes()
            report["resident_bytes"] = streamer.resident_param_bytes()
            report["streamed_bytes"] = streamer.streamed_param_bytes()
            seeker = getattr(streamer, "seeker", None)
            if seeker is not None and hasattr(seeker, "cache_stats"):
                cs = seeker.cache_stats()
                report["ram_cache_bytes"] = cs.get("bytes", 0)
                report["ram_cache_budget"] = cs.get("budget", 0)
                report["ram_hits"] = cs.get("hits", 0)
                report["ram_misses"] = cs.get("misses", 0)
                report["bytes_read"] = cs.get("bytes_read", 0)
        return report

    # -- postprocess -----------------------------------------------------------

    @staticmethod
    def _to_pil(image: torch.Tensor) -> list:
        """(B, 3, H, W) float [-1,1] RGB -> list[PIL.Image] (RGB uint8)."""
        from PIL import Image

        images = (image * 0.5 + 0.5).clamp(0, 1)
        images = images.permute(0, 2, 3, 1).float().cpu().numpy()
        images = (images * 255).round().astype("uint8")
        return [Image.fromarray(img) for img in images]

    # -- main entry (T2I / edit) --------------------------------------------------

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

        # 1. text embeds (the compute dtype follows the transformer)
        enc_dtype = next(self.transformer.parameters()).dtype
        if progress_cb:
            progress_cb("encoding", 0, 1)
        self._onload_text_encoder()
        prompt_embeds = self.text_encoder.encode_prompt(prompt).to(device=self.device, dtype=enc_dtype)
        txt_ids = _prepare_text_ids(prompt_embeds).to(self.device)
        # the text encoder is done for this generation — free its ~8 GB tower
        self._offload_text_encoder()

        # 2-4. denoise + decode (no reference conditioning)
        latents = self._denoise(
            prompt_embeds, txt_ids, height, width,
            num_inference_steps, seed, enc_dtype, progress_cb,
        )
        return self._finish(latents, height, width, output_type, progress_cb=progress_cb)

    @torch.inference_mode()
    def edit(
        self,
        prompt: str,
        images: list,
        *,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 16,
        seed: int | None = None,
        output_type: Literal["pt", "pil"] = "pt",
        progress_cb=None,
    ) -> torch.Tensor | list:
        """Image-to-image editing with reference image(s): ``prompt`` is the
        edit instruction ("add blue flowers to this image"), ``images`` a list
        of PIL images. One reference keeps itself whole (canvas + reflect pad,
        cropped back on output); several are downsized and share a grid — the
        oracle Flux3 recipe.

        ``height``/``width`` override the output size, which defaults to the
        (first) reference's prepared size; a given size disables the crop-back
        (exactly like ``Flux3ImageCondInputStep``).
        """
        from darlun.engine import image_utils

        if not images:
            raise ValueError("edit requires at least one reference image")
        multiple_of = self.vae.vae_scale_factor * 2
        device = self.device

        # 1. reference preprocessing (fill for one, crop for several)
        resize_mode = "fill" if len(images) == 1 else "crop"
        condition_images, reference_crop = image_utils.preprocess_reference_images(images, resize_mode)

        # 2. reference latents: VAE encode (fp32, mode) -> patchify -> BN norm.
        # No randomness, so the latents are step- and seed-independent.
        vae_dtype = next(self.vae.parameters()).dtype
        bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(device, vae_dtype)
        bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.batch_norm_eps).to(
            device, vae_dtype
        )
        from darlun.engine.models.vae.flux2_vae import patchify_latents

        image_cond_latents = []
        for img in condition_images:
            z = self.vae.encode(img.to(device=device, dtype=vae_dtype)).mode()
            z = patchify_latents(z)
            image_cond_latents.append((z - bn_mean) / bn_std)

        # 3. generation size defaults to the first reference's prepared size;
        # an explicit size disables the crop-back (oracle Flux3ImageCondInputStep)
        latent_height, latent_width = image_cond_latents[0].shape[-2:]
        if height is not None or width is not None:
            reference_crop = None
        height = height or latent_height * multiple_of
        width = width or latent_width * multiple_of
        if height % multiple_of != 0 or width % multiple_of != 0:
            raise ValueError(f"height/width must be divisible by {multiple_of}; got {height}x{width}")

        # 4. reference tokens + position ids (negative L per reference index)
        cond_tokens, cond_ids = [], []
        for index, latents in enumerate(image_cond_latents):
            h, w = latents.shape[-2:]
            cond_tokens.append(latents.flatten(2).transpose(1, 2))
            cond_ids.append(
                _prepare_image_ids(h, w, self.IMAGE_ROPE_SCALE, l_coord=-(1 + index))
            )
        enc_dtype = next(self.transformer.parameters()).dtype
        image_cond_hidden_states = torch.cat(cond_tokens, dim=1).to(device=device, dtype=enc_dtype)
        image_cond_ids = torch.cat(cond_ids, dim=0).to(device)

        # 5. text embeds
        if progress_cb:
            progress_cb("encoding", 0, 1)
        self._onload_text_encoder()
        prompt_embeds = self.text_encoder.encode_prompt(prompt).to(device=device, dtype=enc_dtype)
        txt_ids = _prepare_text_ids(prompt_embeds).to(device)
        self._offload_text_encoder()

        # 6-8. denoise with conditioning + decode (crop back to the reference)
        latents = self._denoise(
            prompt_embeds, txt_ids, height, width,
            num_inference_steps, seed, enc_dtype, progress_cb,
            image_cond=(image_cond_hidden_states, image_cond_ids),
        )
        return self._finish(
            latents, height, width, output_type, progress_cb=progress_cb,
            reference_crop=reference_crop,
        )

    def _denoise(
        self,
        prompt_embeds: torch.Tensor,
        txt_ids: torch.Tensor,
        height: int,
        width: int,
        num_inference_steps: int,
        seed: int | None,
        enc_dtype: torch.dtype,
        progress_cb=None,
        image_cond: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The shared denoise loop (T2I and edit): packed noise from a CPU
        generator (reproducible), flow-match Euler at constant shift, optional
        ``image_cond`` reference tokens carried through every step."""
        device = self.device
        multiple_of = self.vae.vae_scale_factor * 2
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

        timesteps, sigmas = self.schedule.set_timesteps(num_inference_steps, device=device)

        cond_hidden = cond_ids = None
        if image_cond is not None:
            cond_hidden, cond_ids = image_cond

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
                image_cond_hidden_states=cond_hidden,
                image_cond_ids=cond_ids,
                target_timestep=target_timestep,
            )
            latents = self.schedule.step(velocity, latents, sigmas[i], sigmas[i + 1])
        return latents

    def _finish(
        self,
        latents: torch.Tensor,
        height: int,
        width: int,
        output_type: str,
        progress_cb=None,
        reference_crop: tuple[int, int, int, int] | None = None,
    ) -> torch.Tensor | list:
        """Shared tail: unpack -> BN denorm -> unpatchify -> VAE decode ->
        postprocess (with the edit path's crop-back to the reference box)."""
        from darlun.engine import image_utils

        if progress_cb:
            progress_cb("decoding", 1, 1)
        image = self._decode(latents, height, width)
        image = image_utils.crop_reference(image, reference_crop)
        if output_type == "pt":
            return image
        return self._to_pil(image)

    def _decode(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Unpack -> BN denorm -> unpatchify -> VAE decode; (B, 3, H, W) float."""
        from darlun.engine.models.vae.flux2_vae import unpatchify_latents

        batch_size, _, num_channels = latents.shape
        latent_height = height // (self.vae.vae_scale_factor * 2)
        latent_width = width // (self.vae.vae_scale_factor * 2)
        latents = latents.view(batch_size, latent_height, latent_width, num_channels).permute(0, 3, 1, 2)

        vae_dtype = next(self.vae.parameters()).dtype
        bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        bn_std = torch.sqrt(self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.batch_norm_eps).to(
            latents.device, latents.dtype
        )
        latents = latents * bn_std + bn_mean
        latents = unpatchify_latents(latents)
        return self.vae.decode(latents.to(vae_dtype))
