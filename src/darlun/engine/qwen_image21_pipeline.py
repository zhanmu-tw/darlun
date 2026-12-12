"""Qwen-Image-2.1 text-to-image pipeline — our engine components (DESIGN.md §4).

Mirrors diffusers 0.43 ``QwenImage21Pipeline`` for the base/Turbo models,
batch size 1, image path (T=1), TEXT-TO-IMAGE first (the edit path with
condition images lands in phase 2; the transformer already supports
edit-shapes — proven bit-exact in the T1 oracle tests).

Recipe (diffusers pipeline_qwenimage21.py, verified line by line):

  prompt -> sys-prompt template (t2i) -> Qwen3VLProcessor (LEFT padding) ->
  text encoder (PRE-final-norm hidden states — the pipeline's unnormalize
  hook) -> masked gather + drop _drop_idx (derived from the processor's chat
  template, NOT hardcoded) -> zero-pad -> schedule (base: dynamic-mu;
  Turbo: explicit sample_sigmas) -> denoise loop (timestep/1000 = sigma;
  optional true-CFG, plain combination — no norm rescale) ->
  unpack -> latent denorm (z * std + mean, MULTIPLICATION unlike 1.0's
  division-by-reciprocal) -> VAE decode (clamped, RGBA 4-channel) -> post.

Seeding contract: ``seed`` creates a CPU generator; noise is drawn on CPU and
moved to the device (diffusers' randn_tensor CPU-generator path), so identical
seeds are reproducible across machines.

No KV cache in this port: diffusers documents cache on/off as ULP-level
different in reduced precision ("fix a sample by fixing this flag"), so the
oracle tests run diffusers with use_kv_cache=False. The cache lands with M2.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from darlun.engine.models.sampler.flow_match_euler import FlowMatchEulerSchedule
from darlun.engine.prompt_cache import PromptEmbedCache

logger = logging.getLogger("darlun.engine")

# diffusers QwenImage21Pipeline.__init__ — verbatim
SYS_PROMPT = "Comprehend and analyze the provided prompt."
PROMPT_TEMPLATE_T2I = (
    f"<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n"
    f"<|im_start|>user\n{{}}<|im_end|>\n"
    f"<|im_start|>assistant\n"
)


class DarlunQwenImage21Pipeline:
    """End-to-end Qwen-Image-2.1 T2I pipeline over our engine's model modules."""

    def __init__(
        self,
        transformer,
        text_encoder,
        processor,
        vae,
        schedule: FlowMatchEulerSchedule | None = None,
        sample_sigmas: list[float] | None = None,
        device: str | torch.device = "cpu",
        compile: bool = False,
        compile_transformer: bool = False,
    ):
        self.transformer = transformer
        self.text_encoder = text_encoder
        self.processor = processor
        self.vae = vae
        self.schedule = schedule if schedule is not None else FlowMatchEulerSchedule()
        self.sample_sigmas = sample_sigmas
        self.device = torch.device(device)

        # prompt conditioning is deterministic for a given prompt: cache it so a
        # repeated prompt (the dominant workflow — iterate on seed/strength)
        # skips the I/O-bound text-encoder encode entirely (bit-identical).
        self._prompt_cache = PromptEmbedCache()

        # recipe constants derived from the processor (not hardcoded — they
        # track the processor's chat template, as diffusers does)
        sys_message = [{"role": "system", "content": [{"type": "text", "text": SYS_PROMPT}]}]
        sys_tokens = processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)
        self._drop_idx = len(sys_tokens[0])
        self._img_token_id = processor.tokenizer.encode("<|image_pad|>")[0]

        # opt-in torch.compile (ULP-level approximation — never the bit-exact
        # default). VAE decode compiles cleanly. The transformer compiles only
        # when requested AND every block is pinned (streaming hooks break a
        # captured graph); it requires the real-arithmetic RoPE (rope_real),
        # which is set at load time by from_pretrained.
        self._compiled_decode = None
        self._compiled_blocks = None
        if compile:
            self._compiled_decode = self._compile_vae_decode()
        if compile_transformer:
            streamer = getattr(self.transformer, "_streamer", None)
            if streamer is not None and not streamer.fully_pinned:
                logger.warning(
                    "--compile-transformer: transformer is streamed (not fully pinned); skipping"
                )
            else:
                # compile ONLY the repeated block stack — the forward's metadata
                # setup (.tolist()/int-item) stays eager so there are no breaks.
                self.transformer._compiled_blocks = torch.compile(self.transformer._run_blocks)
                self._compiled_blocks = self.transformer._compiled_blocks

    def _full_res_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Full-res VAE decode (post_quant_conv -> decoder -> clamp) — the hot
        path torch.compile targets. Mirrors ``QwenImage21VAE.decode`` for the
        no-tiling branch, minus the shape/tiling guards (which would just add
        graph breaks)."""
        out = self.vae.decoder(self.vae.post_quant_conv(z), first_chunk=True)
        return torch.clamp(out, min=-1.0, max=1.0)

    def _compile_vae_decode(self):
        try:
            return torch.compile(self._full_res_decode)
        except Exception as exc:  # pragma: no cover - environment-dependent
            logger.warning("torch.compile on the VAE decode failed (%s); using eager decode", exc)
            return None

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
        compile: bool = False,
        compile_transformer: bool = False,
        te_quant: str = "bf16",
        prewarm_te: bool = True,
        te_prewarm_headroom_gb: float = 6.0,
        processor=None,
    ) -> "DarlunQwenImage21Pipeline":
        """Assemble from a Qwen-Image-2.1 diffusers-format model directory.

        Expects ``transformer/``, ``text_encoder/``, ``vae/``, ``processor/``,
        ``scheduler/scheduler_config.json`` and ``model_index.json`` (the
        official Qwen/Qwen-Image-2.1[-Turbo] layout; GGUF transformer weights
        work too — the loader picks the seeker by file type).

        ``prewarm_te``: read the text encoder into the OS page cache at load
        when free RAM clearly covers it plus ``te_prewarm_headroom_gb``, so the
        first prompt encodes from RAM (~3s) instead of a cold ~8.5s disk read.
        Reclaimable and co-tenant safe (see :func:`loader.load_text_encoder21`).
        """
        from darlun.engine import loader

        model_dir = Path(model_dir)
        device = torch.device(device)
        ram_budget_bytes = int(ram_budget_gb * 1e9)
        vram_budget_bytes = int(vram_budget_gb * 1e9)

        transformer = loader.load_transformer21(
            model_dir / "transformer",
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes,
            vram_budget_bytes=vram_budget_bytes, stream=stream,
            rope_real=compile_transformer,
        )
        text_encoder = loader.load_text_encoder21(
            model_dir / "text_encoder",
            device=device, dtype=dtype, ram_budget_bytes=ram_budget_bytes, stream=stream,
            te_quant=te_quant,
            prewarm=prewarm_te,
            prewarm_headroom_bytes=int(te_prewarm_headroom_gb * 2**30),
        )
        vae = loader.load_vae21(model_dir / "vae", device=device, dtype=dtype)

        if processor is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(str(model_dir / "processor"))

        schedule_cfg = {}
        sched_path = model_dir / "scheduler" / "scheduler_config.json"
        if sched_path.exists():
            schedule_cfg = json.loads(sched_path.read_text())
        sample_sigmas = None
        index_path = model_dir / "model_index.json"
        if index_path.exists():
            sample_sigmas = json.loads(index_path.read_text()).get("sample_sigmas") or None

        pipe = cls(
            transformer, text_encoder, processor, vae,
            schedule=FlowMatchEulerSchedule.from_config_dict(schedule_cfg) if schedule_cfg else None,
            sample_sigmas=sample_sigmas,
            device=device,
            compile=compile,
            compile_transformer=compile_transformer,
        )
        # free the text encoder's ~1.2 GB embed table at idle (it is only needed
        # during prompt encoding; _encode_prompt re-loads it on demand) and
        # release the allocator segments the load churn left reserved
        pipe._offload_text_encoder()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return pipe

    # -- latents packing (diffusers _pack_latents / _unpack_latents, verbatim) --

    @staticmethod
    def _pack_latents(latents: torch.Tensor) -> torch.Tensor:
        # 2.1 consumes latents unpatched: packing is a plain spatial flatten
        b, _, c, h, w = latents.shape
        return latents.view(b, c, h * w).transpose(1, 2)

    @staticmethod
    def _unpack_latents(latents: torch.Tensor, height: int, width: int, vae_scale: int) -> torch.Tensor:
        b, _, c = latents.shape
        height = 2 * (int(height) // (vae_scale * 2))
        width = 2 * (int(width) // (vae_scale * 2))
        return latents.transpose(1, 2).reshape(b, c, 1, height, width)

    # -- postprocess -----------------------------------------------------------

    @staticmethod
    def _to_pil(image: torch.Tensor) -> list:
        """(B, 4, H, W) float [-1,1] RGBA -> list[PIL.Image] (RGBA uint8)."""
        from PIL import Image

        images = (image * 0.5 + 0.5).clamp(0, 1)
        images = images.permute(0, 2, 3, 1).float().cpu().numpy()
        images = (images * 255).round().astype("uint8")
        return [Image.fromarray(img) for img in images]

    # -- prompt encoding (diffusers _get_qwen_prompt_embeds, T2I path) ----------

    def _onload_text_encoder(self):
        """Move the TE's resident (non-meta) params back to the GPU. The
        streamed layers are materialized per-block by the streamer hooks."""
        for p in self.text_encoder.parameters():
            if not p.is_meta and p.device.type == "cpu":
                p.data = p.data.to(self.device)

    def _offload_text_encoder(self):
        """Free the TE's resident VRAM (embed_tokens ~1.2 GB) after encoding —
        it is not needed again until the next prompt."""
        for p in self.text_encoder.parameters():
            if not p.is_meta and p.device.type == "cuda":
                p.data = p.data.detach().cpu()
        streamer = getattr(self.text_encoder, "_streamer", None)
        if streamer is not None:
            streamer.release_resident_refs()

    def _offload_transformer(self):
        """Move the transformer's pin set (blocks kept resident across denoise
        steps) to CPU so a full-res VAE decode has room. The seeker's warm RAM
        cache makes re-pinning cheap."""
        # a torch.compile'd block stack captures the pinned tensors by identity;
        # moving them to CPU (and back as fresh tensors) invalidates that graph,
        # so drop it and fall back to eager for later generations
        if self._compiled_blocks is not None:
            self._compiled_blocks = None
            self.transformer._compiled_blocks = None
        streamer = getattr(self.transformer, "_streamer", None)
        if streamer is not None:
            streamer.offload_pinned()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _onload_transformer(self):
        """Re-pin the transformer's blocks on-device (idempotent)."""
        streamer = getattr(self.transformer, "_streamer", None)
        if streamer is not None:
            streamer.onload_pinned()

    def _needs_offload_for_decode(self) -> bool:
        """True when free VRAM is too tight for a full-res VAE decode without
        first offloading the transformer pin set (a co-tenant / small-GPU case).
        On a card with headroom we decode in place — no offload/reload trip."""
        if self.device.type != "cuda":
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        return free < 3_000_000_000

    @staticmethod
    def _estimate_full_res_peak(height: int, width: int) -> int:
        """Rough peak activation of a full-res VAE decode, in bytes.

        The Wan-family decoder's biggest stage is roughly (H/2 x W/2 x 1152)
        in bf16; double it to cover the in-flight sibling buffers. ~1.2 GB at
        1024², ~4.8 GB at 2048², ~19 GB at 4096².
        """
        return (height // 2) * (width // 2) * 1152 * 2 * 2

    def _full_res_decode_fits(self, height: int, width: int) -> bool:
        """Whether a full-res decode at (height, width) fits in free VRAM.
        On CPU there is no OOM concern, so always full-res."""
        if self.device.type != "cuda":
            return True
        free, _ = torch.cuda.mem_get_info(self.device)
        return free > self._estimate_full_res_peak(height, width) + 512 * 2**20

    def _decode_adaptive(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode full-res when it fits, otherwise tile (small GPU / large
        image). Tiling is a memory fallback, not the default, so the common
        case stays seam-free. The full-res path uses the compiled decoder when
        ``--compile`` is on."""
        vae_scale = self.vae.spatial_compression_ratio
        height = latents.shape[-2] * vae_scale
        width = latents.shape[-1] * vae_scale
        if self._full_res_decode_fits(height, width):
            if self._compiled_decode is not None:
                try:
                    return self._compiled_decode(latents)
                except Exception as exc:  # lazy compile fails on first call
                    logger.warning("compiled VAE decode failed (%s); falling back to eager", exc)
                    self._compiled_decode = None
            return self.vae.decode(latents)
        self.vae.enable_tiling()
        try:
            return self.vae.decode(latents)
        finally:
            self.vae.disable_tiling()

    def _log_vram(self, tag: str):
        if self.device.type == "cuda":
            logger.info(
                "VRAM %s: allocated=%.2f GB (peak %.2f GB) on %s",
                tag,
                torch.cuda.memory_allocated(self.device) / 1e9,
                torch.cuda.max_memory_allocated(self.device) / 1e9,
                self.device,
            )

    def memory_report(self) -> dict:
        """Engine memory breakdown for the dashboard: VRAM (pinned/resident),
        RAM cache (packed weights), and disk I/O (cumulative bytes streamed)."""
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

    def _encode_prompt(self, prompt: str, device: torch.device, dtype: torch.dtype):
        """Returns (prompt_embeds (B, L, H), mask (B, L) or None, image_pad_mask (B, L) bool)."""
        # serve a repeat prompt from the cache (bit-identical to a fresh encode)
        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            embeds, mask, image_pad_mask = cached
            return (
                embeds.to(dtype=dtype, device=device),
                None if mask is None else mask.to(device),
                image_pad_mask.to(device),
            )

        self._onload_text_encoder()
        # Qwen has no bos token: an empty string leaves the encoder nothing to read
        p = " " if not prompt else prompt
        txt = [PROMPT_TEMPLATE_T2I.format(p)]
        # NOTE: `text=` is a KEYWORD — Qwen3VLProcessor.__call__ has `images`
        # as its first positional, so passing the list positionally would make
        # the processor treat the prompt string as an image.
        model_inputs = self.processor(
            text=txt, padding=True, padding_side="left", return_tensors="pt"
        ).to(device)

        # pre-final-norm hidden states (our TE's default output convention)
        hidden = self.text_encoder(model_inputs.input_ids, model_inputs.attention_mask)

        # per-sequence valid-token gather (masked extract), then drop the
        # system-role prefix (length derived from the processor's chat template)
        bool_mask = model_inputs.attention_mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden[bool_mask]
        split = torch.split(selected, valid_lengths.tolist(), dim=0)
        split = [e[self._drop_idx:] for e in split]

        sample_ids = model_inputs.input_ids[bool_mask]
        id_split = torch.split(sample_ids, valid_lengths.tolist(), dim=0)
        image_pad_list = [(e[self._drop_idx:] == self._img_token_id) for e in id_split]

        attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split]
        max_len = max(e.size(0) for e in split)
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_len - u.size(0), u.size(1))]) for u in split]
        )
        encoder_attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_len - u.size(0))]) for u in attn_mask_list]
        )
        image_pad_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_len - u.size(0))]) for u in image_pad_list]
        )

        # a mask that carries no information is dropped (attention backends
        # reject it; diffusers does the same)
        if encoder_attention_mask.all():
            encoder_attention_mask = None

        result = (
            prompt_embeds.to(dtype=dtype, device=device),
            encoder_attention_mask,
            image_pad_mask.to(device),
        )
        # store on CPU (embeds are ~KBs of tokens, not GBs of weights) so a
        # repeated prompt never re-pays the encode or its NVMe read
        self._prompt_cache.put(prompt, (
            result[0].cpu(),
            None if result[1] is None else result[1].cpu(),
            result[2].cpu(),
        ))
        return result

    # -- main entry (T2I) -------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 40,
        true_cfg_scale: float = 1.0,
        seed: int | None = None,
        output_type: Literal["pt", "pil"] = "pt",
        progress_cb=None,
    ) -> torch.Tensor | list:
        """Text-to-image. ``output_type='pt'``: raw decoded tensor (B, 4, H, W)
        clamped [-1,1] (RGBA). ``'pil'``: list of RGBA PIL images.

        ``progress_cb(phase, step, total)`` reports coarse progress: phase is
        "encoding" | "denoising" | "decoding"; step/total is the denoise step.
        """
        vae_scale = self.vae.spatial_compression_ratio
        if height % (vae_scale * 2) != 0 or width % (vae_scale * 2) != 0:
            raise ValueError(
                f"height/width must be divisible by {vae_scale * 2}; got {height}x{width}"
            )
        device = self.device

        # latents dtype follows the text encoder (diffusers: prompt_embeds.dtype)
        enc_dtype = next(self.text_encoder.parameters()).dtype

        # 1. prompt embeds
        if progress_cb:
            progress_cb("encoding", 0, 1)
        prompt_embeds, prompt_mask, image_pad_mask = self._encode_prompt(prompt, device, enc_dtype)
        self._log_vram("after encode")
        do_true_cfg = true_cfg_scale > 1 and negative_prompt is not None
        neg_embeds = neg_mask = neg_image_pad = None
        if do_true_cfg:
            neg_embeds, neg_mask, neg_image_pad = self._encode_prompt(negative_prompt, device, enc_dtype)
        # the text encoder is done for this generation — free its ~1.2 GB embed table
        self._offload_text_encoder()

        # 2. initial latents: packed noise, CPU-generator for reproducibility
        num_channels_latents = self.transformer.in_channels
        h_lat = 2 * (height // (vae_scale * 2))
        w_lat = 2 * (width // (vae_scale * 2))
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        latents = torch.randn(
            (1, 1, num_channels_latents, h_lat, w_lat),
            generator=generator, device="cpu", dtype=enc_dtype,
        ).to(device)
        latents = self._pack_latents(latents)

        # 3. joint-sequence layout: img_shapes + img_mask (target slots appended).
        # Each guidance branch carries its OWN img_mask — the negative prompt's
        # text length differs, so its image_pad_mask (and thus the joint mask)
        # differs (diffusers appends target slots per branch).
        img_shapes = [[(1, height // vae_scale, width // vae_scale)]]
        target_slots = latents.shape[1] // 4
        img_mask = torch.cat([image_pad_mask, image_pad_mask.new_ones(1, target_slots)], dim=1)
        neg_img_mask = None
        if do_true_cfg:
            neg_img_mask = torch.cat(
                [neg_image_pad, neg_image_pad.new_ones(1, target_slots)], dim=1
            )

        # 4. schedule: Turbo's explicit sample_sigmas win; else dynamic-mu grid
        image_seq_len = latents.shape[1]
        if self.sample_sigmas:
            timesteps, sigmas = self.schedule.set_timesteps(sigmas=self.sample_sigmas, device=device)
            num_inference_steps = len(timesteps)
        else:
            timesteps, sigmas = self.schedule.set_timesteps(
                num_inference_steps, image_seq_len, device=device
            )

        # 5. denoise loop
        self._onload_transformer()  # re-pin if a prior decode left it offloaded
        for i in range(num_inference_steps):
            if progress_cb:
                progress_cb("denoising", i, num_inference_steps)
            timestep = timesteps[i].expand(1).to(latents.dtype)
            noise_pred = self.transformer(
                latents, prompt_embeds, timestep / 1000, img_shapes, img_mask, prompt_mask
            )
            noise_pred = noise_pred[:, -latents.shape[1]:]
            if do_true_cfg:
                neg_pred = self.transformer(
                    latents, neg_embeds, timestep / 1000, img_shapes, neg_img_mask, neg_mask
                )
                neg_pred = neg_pred[:, -latents.shape[1]:]
                # 2.1 true-CFG: plain combination, NO per-token norm rescale
                noise_pred = neg_pred + true_cfg_scale * (noise_pred - neg_pred)
            latents = self.schedule.step(noise_pred, latents, sigmas[i], sigmas[i + 1])

        # 6. decode: unpack -> denorm (z * std + mean, MULTIPLICATION — unlike
        # 1.0's division-by-reciprocal) -> VAE
        if progress_cb:
            progress_cb("decoding", 1, 1)
        self._log_vram("after denoise (pre-decode)")
        latents = self._unpack_latents(latents, height, width, vae_scale)
        latents = latents.to(next(self.vae.parameters()).dtype)
        z_dim = self.vae.z_dim
        mean = (
            torch.tensor(self.vae.latents_mean).view(1, z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        )
        std = (
            torch.tensor(self.vae.latents_std).view(1, z_dim, 1, 1, 1).to(latents.device, latents.dtype)
        )
        latents = latents * std + mean
        # Decode: full-res when it fits (seam-free), tiled as a memory fallback.
        # Offload the pin set only when VRAM is tight (co-tenant); otherwise
        # decode in place and skip the offload/reload round-trip.
        offload = self._needs_offload_for_decode()
        if offload:
            self._offload_transformer()
        try:
            image = self._decode_adaptive(latents)[:, :, 0]
        finally:
            if offload:
                try:
                    self._onload_transformer()
                except RuntimeError:
                    pass  # decode already failed; re-pin happens on the next request

        if output_type == "pt":
            return image
        return self._to_pil(image)