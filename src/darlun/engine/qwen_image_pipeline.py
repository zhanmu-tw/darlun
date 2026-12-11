"""Qwen-Image text-to-image pipeline — our engine components (DESIGN.md §4).

Mirrors diffusers ``QwenImagePipeline.__call__`` for the base
(non-guidance-distilled) model, image path (T=1), batch size 1:

  prompt -> encode_prompt (template + drop 34) -> packed latents ->
  flow-match Euler schedule (dynamic mu, exponential shift, terminal stretch) ->
  denoise loop (true-CFG with per-token norm rescale iff negative_prompt given;
  diffusers default negative_prompt=None -> single pass) -> unpack ->
  latent denorm (z / (1/std) + mean, in latents dtype) -> VAE decode (clamped)

Seeding contract: ``seed`` creates a CPU generator; noise is drawn on CPU and
moved to the device (diffusers' randn_tensor CPU-generator path), so identical
seeds are reproducible across machines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch

from darlun.engine.models.sampler.flow_match_euler import FlowMatchEulerSchedule
from darlun.engine.models.text_encoder.prompting import encode_prompt


class DarlunQwenImagePipeline:
    """End-to-end text-to-image pipeline over our engine's model modules."""

    def __init__(
        self,
        transformer,
        text_encoder,
        tokenizer,
        vae,
        schedule: FlowMatchEulerSchedule | None = None,
        device: str | torch.device = "cpu",
    ):
        self.transformer = transformer
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.vae = vae
        self.schedule = schedule if schedule is not None else FlowMatchEulerSchedule()
        self.device = torch.device(device)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        vram_budget_gb: float = 8.0,
        ram_budget_gb: float = 8.0,
        stream: bool = True,
        tokenizer=None,
    ) -> "DarlunQwenImagePipeline":
        """Assemble the pipeline from a diffusers-format model directory.

        ``stream=True``: transformer/text-encoder built on the meta device and
        streamed block-by-block through the seeker (M1 naive, synchronous);
        the VAE stays resident (~254 MB). ``stream=False``: fully resident
        (big-GPU path / testing). ``tokenizer``: inject a tokenizer callable
        (tests); default loads the directory's HF fast tokenizer.
        """
        from darlun.engine import loader

        model_dir = Path(model_dir)
        device = torch.device(device)
        ram_budget_bytes = int(ram_budget_gb * 1e9)

        transformer = loader.load_transformer(
            model_dir / "transformer",
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes, stream=stream,
        )
        text_encoder = loader.load_text_encoder(
            model_dir / "text_encoder",
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes, stream=stream,
        )
        vae = loader.load_vae(model_dir / "vae", device=device, dtype=dtype)
        if tokenizer is None:
            tokenizer = loader.load_tokenizer(model_dir / "tokenizer")

        # M1 budget check: warn when the resident footprint exceeds the budget
        # (pinning/enforcement lands with M2; naive streaming ignores it)
        resident_bytes = 0
        for mod in (transformer, text_encoder, vae):
            for p in mod.parameters():
                if p.device.type != "meta":
                    resident_bytes += p.numel() * p.element_size()
        if resident_bytes > vram_budget_gb * 1e9 and device.type == "cuda":
            import logging

            logging.getLogger("darlun.engine").warning(
                "resident footprint %.2f GB exceeds vram_budget %.2f GB "
                "(M1 does not enforce pinning yet — M2 will)",
                resident_bytes / 1e9, vram_budget_gb,
            )

        pipe = cls(transformer, text_encoder, tokenizer, vae, device=device)
        pipe._stream_refs = (transformer, text_encoder)  # keep streamer/seeker refs explicit
        return pipe

    # -- latents packing (diffusers _pack_latents / _unpack_latents, verbatim) --

    @staticmethod
    def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
        b, _, c, h, w = latents.shape  # (B, 1, C, h, w)
        latents = latents.view(b, c, h // 2, 2, w // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        return latents.reshape(b, (h // 2) * (w // 2), c * 4)

    @staticmethod
    def _unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale: int) -> torch.Tensor:
        b, num_patches, channels = latents.shape
        height = 2 * (int(height) // (vae_scale * 2))
        width = 2 * (int(width) // (vae_scale * 2))
        latents = latents.view(b, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)
        return latents.reshape(b, channels // (2 * 2), 1, height, width)

    # -- postprocess (diffusers VaeImageProcessor chain) --

    @staticmethod
    def _to_pil(image: torch.Tensor) -> list:
        """(B, 3, H, W) float [-1,1] -> list[PIL.Image] (RGB uint8).

        Mirrors diffusers: denormalize (x*0.5+0.5).clamp(0,1) -> permute ->
        numpy -> (*255).round().astype(uint8) -> Image.fromarray.
        """
        from PIL import Image

        images = (image * 0.5 + 0.5).clamp(0, 1)
        images = images.permute(0, 2, 3, 1).float().cpu().numpy()
        images = (images * 255).round().astype("uint8")
        return [Image.fromarray(img) for img in images]

    # -- main entry --

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        true_cfg_scale: float = 4.0,
        seed: int | None = None,
        output_type: Literal["pt", "pil"] = "pt",
        progress_cb=None,
    ) -> torch.Tensor | list:
        """Text-to-image.

        ``output_type='pt'``: raw decoded tensor (B, 3, H, W), clamped [-1, 1].
        ``output_type='pil'``: list of RGB PIL images.
        """
        vae_scale = self.vae.spatial_compression_ratio
        if height % (vae_scale * 2) != 0 or width % (vae_scale * 2) != 0:
            raise ValueError(
                f"height/width must be divisible by {vae_scale * 2} (vae_scale*2); "
                f"got {height}x{width}"
            )
        device = self.device

        # latents dtype follows the text encoder (diffusers: prompt_embeds.dtype)
        enc_dtype = next(self.text_encoder.parameters()).dtype

        # 1. prompt embeds (our recipe: template + drop 34 + masked gather)
        prompt_embeds, prompt_mask = encode_prompt(
            self.tokenizer, self.text_encoder, prompt, device=device, dtype=enc_dtype
        )
        do_true_cfg = true_cfg_scale > 1 and negative_prompt is not None
        if true_cfg_scale > 1 and negative_prompt is None:
            import logging

            logging.getLogger("darlun.engine").warning(
                "true_cfg_scale is passed as %s, but classifier-free guidance is not "
                "enabled since no negative_prompt is provided.",
                true_cfg_scale,
            )
        neg_embeds = neg_mask = None
        if do_true_cfg:
            neg_embeds, neg_mask = encode_prompt(
                self.tokenizer, self.text_encoder, negative_prompt, device=device, dtype=enc_dtype
            )

        # 2. initial latents: packed noise, CPU-generator for reproducibility
        num_channels_latents = self.transformer.in_channels // 4
        h_lat = 2 * (height // (vae_scale * 2))
        w_lat = 2 * (width // (vae_scale * 2))
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        latents = torch.randn(
            (1, 1, num_channels_latents, h_lat, w_lat),
            generator=generator,
            device="cpu",
            dtype=enc_dtype,
        ).to(device)
        latents = self._pack_latents(latents)

        # 3. schedule (dynamic mu from packed seq len)
        image_seq_len = latents.shape[1]
        img_shapes = [(1, height // vae_scale // 2, width // vae_scale // 2)]
        timesteps, sigmas = self.schedule.set_timesteps(
            num_inference_steps, image_seq_len, device=device
        )

        # 4. denoise loop
        for i in range(num_inference_steps):
            if progress_cb:
                progress_cb("denoising", i, num_inference_steps)
            timestep = timesteps[i].expand(1).to(latents.dtype)
            noise_pred = self.transformer(
                latents, prompt_embeds, prompt_mask, timestep / 1000, img_shapes
            )
            if do_true_cfg:
                neg_pred = self.transformer(
                    latents, neg_embeds, neg_mask, timestep / 1000, img_shapes
                )
                comb_pred = neg_pred + true_cfg_scale * (noise_pred - neg_pred)
                # per-token norm rescale to the cond prediction's norm (diffusers true-CFG)
                cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                noise_pred = comb_pred * (cond_norm / noise_norm)
            latents = self.schedule.step(noise_pred, latents, sigmas[i], sigmas[i + 1])

        # 5. decode: unpack -> denorm (pipeline-level, in latents dtype) -> VAE
        latents = self._unpack_latents(latents, height, width, vae_scale)
        latents = latents.to(next(self.vae.parameters()).dtype)
        z_dim = self.vae.z_dim
        mean = (
            torch.tensor(self.vae.latents_mean)
            .view(1, z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        std_inv = (
            (1.0 / torch.tensor(self.vae.latents_std))
            .view(1, z_dim, 1, 1, 1)
            .to(latents.device, latents.dtype)
        )
        latents = latents / std_inv + mean
        image = self.vae.decode(latents)[:, :, 0]

        if output_type == "pt":
            return image
        return self._to_pil(image)