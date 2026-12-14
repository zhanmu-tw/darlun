"""SDXL-Lightning 4-step pipeline — DARLUN's first real engine (M2).

Hybrid runtime (FLASH-PLAN.md §9.6, decision 2026-12-14): diffusers model
*definitions* (UNet2DConditionModel, AutoencoderKL, EulerDiscreteScheduler,
CLIP text encoders) under DARLUN's discipline —

- **loading**: meta-init + one-tensor streaming assignment
  (``loader.assign_model_safetensors``) for the 5.1GB UNet; plain fp16
  ``from_pretrained`` for the small components; catalog-driven download with
  sha256 verification (``engine.download``).
- **loop**: DARLUN owns it — guidance-free distillation (no CFG, single UNet
  forward per step), per-step timing via ``step_cb``, CPU-seed determinism,
  embedding cache outside the loop (spec §7.5).

Conditioning contract (verified against diffusers 0.43 source, 2026-12-14):
  encode  — 2×CLIP, pad-to-77, ``hidden_states[-2]`` each, concat dim=-1 →
            ``(1,77,2816)``; pooled = TE2 ``text_embeds`` ``(1,1280)``.
  denoise — EulerDiscreteScheduler, **timestep_spacing="trailing"** (ByteDance
            official recipe): 4-step timesteps are exactly the lightning
            distillation schedule [999, 749, 499, 249] (the base config's
            "leading" spacing gives [751, 501, 251, 1] — wrong for this
            checkpoint). scaled_linear betas 0.00085→0.012, steps_offset=1.
            UNet gets ``added_cond_kwargs={"text_embeds": pooled,
            "time_ids": [h,w,0,0,h,w]}``; guidance-free (no CFG).
  decode  — VAE ÷ scaling_factor, fp32 (fp16 VAE overflows to NaN), clamp → PIL.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

# torch/diffusers/transformers stay lazy so CLI ``--help`` and CPU unit tests
# never pay import cost (spec §6 warm-to-ready).

VAE_SCALE = 8          # SDXL VAE downsample factor


def latent_shape(width: int, height: int) -> tuple[int, ...]:
    """Latent tensor shape for a target size: (1, 4, h/8, w/8).

    Batch dim is mandatory — Conv2d silently accepts unbatched 3D input
    (treating it as one sample) and the failure surfaces much later as a
    GroupNorm shape error. Verified the hard way on owl, 2026-12-14.
    """
    return 1, 4, height // VAE_SCALE, width // VAE_SCALE


def time_ids(width: int, height: int) -> list[int]:
    """SDXL added conditioning: original_size + crop + target_size."""
    return [height, width, 0, 0, height, width]


class SdxlLightningPipeline:
    """SDXL-Lightning (4-step, guidance-free). Satisfies engine.Pipeline."""

    name = "sdxl-lightning"
    steps_default = 4
    max_steps = 8

    def __init__(self, variant: str | None = None, device: str | None = None,
                 *, cache_root: str | Path | None = None, verify: bool = True):
        # absolute imports: this module sits 3 levels under the top package
        from darlun.catalog import load_catalog
        from darlun.engine.cache import EmbeddingCache
        from darlun.engine.download import download_model

        self.variant = variant or "fp16"
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        # cache lives on the model device (spec §7.5: VRAM-resident) — a
        # CPU-defaulted cache would hand CPU tensors to denoise on a hit
        self.cache = EmbeddingCache(device=self.device)

        cat = load_catalog()
        entry = cat["models"][self.name]
        paths = download_model(entry, dest=cache_root, variant=self.variant, verify=verify)
        self._load_components(paths)

    # -- loading -------------------------------------------------------------

    @staticmethod
    def _strip_config(c: dict) -> dict:
        """Repo config.json → constructor kwargs (drop metadata keys that
        transformers/diffusers don't accept as init arguments)."""
        return {k: v for k, v in c.items()
                if k not in ("architectures", "transformers_version", "_class_name",
                             "_diffusers_version", "_name_or_path", "model_type")}

    def _load_components(self, paths: list[Path]) -> None:
        import json

        from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
        from transformers import (AutoTokenizer, CLIPTextConfig, CLIPTextModel,
                                  CLIPTextModelWithProjection)

        from darlun.engine.loader import assign_model_safetensors

        by_dir: dict[Path, list[Path]] = defaultdict(list)
        for p in paths:
            by_dir[p.parent].append(p)

        def find(fname: str) -> Path:
            hits = [p for ps in by_dir.values() for p in ps if p.name == fname]
            if not hits:
                raise RuntimeError(f"downloaded set is missing {fname!r}")
            return hits[0]

        def dirs_with(*fnames: str) -> list[Path]:
            return sorted(d for d, ps in by_dir.items()
                          if all(any(p.name == f for p in ps) for f in fnames))

        # -- tokenizers (vocab.json marks a tokenizer dir) --------------------
        tok_dirs = dirs_with("vocab.json")
        if len(tok_dirs) != 2:
            raise RuntimeError(f"expected 2 tokenizer dirs, found {tok_dirs}")
        by_name = {d.name: d for d in tok_dirs}
        self.tok1 = AutoTokenizer.from_pretrained(str(by_name.get("tokenizer", tok_dirs[0])))
        self.tok2 = AutoTokenizer.from_pretrained(str(by_name.get("tokenizer_2", tok_dirs[1])))

        # -- UNet: architecture from base config, weights from the lightning
        # file. Meta init = zero host RAM; the 5.1GB checkpoint streams one
        # tensor at a time straight to the device (assign_model_safetensors).
        unet_cfg_path = next(p for d in by_dir for p in d.iterdir()
                             if d.name == "unet" and p.name == "config.json")
        unet_cfg = self._strip_config(json.loads(unet_cfg_path.read_text()))
        with torch.device("meta"):
            self.unet = UNet2DConditionModel(**unet_cfg)
        self._unet_report = assign_model_safetensors(
            self.unet, find("sdxl_lightning_4step_unet.safetensors"),
            device=self.device, dtype=torch.float16)
        self.unet.eval().requires_grad_(False)

        # -- text encoders: same path (fp16 checkpoints, identity keys;
        # transformers 5.x needs the config class, not raw kwargs)
        te_dirs = dirs_with("config.json", "model.fp16.safetensors")
        if len(te_dirs) != 2:
            raise RuntimeError(f"expected 2 text-encoder dirs, found {te_dirs}")
        te_by_name = {d.name: d for d in te_dirs}
        d1 = te_by_name.get("text_encoder", te_dirs[0])
        d2 = te_by_name.get("text_encoder_2", te_dirs[1])
        with torch.device("meta"):
            self.te1 = CLIPTextModel(CLIPTextConfig(**self._strip_config(
                json.loads((d1 / "config.json").read_text()))))
            self.te2 = CLIPTextModelWithProjection(CLIPTextConfig(**self._strip_config(
                json.loads((d2 / "config.json").read_text()))))
        # transformers 5.x flattened CLIPTextModel (no `text_model.` wrapper),
        # while these diffusers-convention checkpoints keep the legacy prefix.
        # TE2 (WithProjection) still uses text_model.* — verified 2026-12-14,
        # identity on both. Strip the prefix only where the model dropped it.
        te1_keys = {n for n, _ in self.te1.named_parameters()}
        te1_remap = (lambda k: k.removeprefix("text_model.")
                     if k.startswith("text_model.") and k.removeprefix("text_model.") in te1_keys
                     else k)
        assign_model_safetensors(self.te1, d1 / "model.fp16.safetensors",
                                 device=self.device, dtype=torch.float16,
                                 remap=te1_remap)
        assign_model_safetensors(self.te2, d2 / "model.fp16.safetensors",
                                 device=self.device, dtype=torch.float16)
        self.te1.eval().requires_grad_(False)
        self.te2.eval().requires_grad_(False)

        # -- VAE + scheduler
        vae_dir = dirs_with("diffusion_pytorch_model.fp16.safetensors")[0]
        vae_cfg = self._strip_config(json.loads((vae_dir / "config.json").read_text()))
        with torch.device("meta"):
            self.vae = AutoencoderKL(**vae_cfg)
        # SDXL's fp16 VAE decode is numerically unstable (GroupNorm/GELU overflow
        # → NaN → black image). diffusers itself keeps the VAE in fp32 even in
        # fp16 UNet pipelines; the fp16 checkpoint upcasts cleanly. VRAM cost is
        # ~+170MB on a 24GB card — negligible.
        assign_model_safetensors(self.vae,
                                 vae_dir / "diffusion_pytorch_model.fp16.safetensors",
                                 device=self.device, dtype=torch.float32)
        self.vae.eval().requires_grad_(False)

        # ByteDance's official recipe: trailing spacing → the distillation
        # schedule [999, 749, 499, 249] for 4 steps (base config's "leading"
        # gives [751, 501, 251, 1] — wrong timesteps for this checkpoint).
        self.scheduler = EulerDiscreteScheduler.from_config(
            json.loads(find("scheduler_config.json").read_text()),
            timestep_spacing="trailing")

    # -- pipeline protocol ----------------------------------------------------

    def _tokenize(self, tok, prompt: str) -> torch.Tensor:
        out = tok(prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt")
        return out.input_ids.to(self.device)

    def encode(self, prompt: str, **kw) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (prompt_embeds (1,77,2816), pooled (1,1280)) — both cacheable."""
        with torch.no_grad():
            h1 = self.te1(self._tokenize(self.tok1, prompt),
                          output_hidden_states=True).hidden_states[-2]
            out2 = self.te2(self._tokenize(self.tok2, prompt),
                            output_hidden_states=True)
            h2 = out2.hidden_states[-2]
            pooled = getattr(out2, "text_embeds", None)
            if pooled is None:  # transformers version drift guard
                pooled = getattr(out2, "pooler_output", None)
            if pooled is None:
                raise RuntimeError("TE2 produced no pooled embedding")
            embeds = torch.cat([h1, h2], dim=-1).to(device=self.device, dtype=torch.float16)
            pooled = pooled.to(device=self.device, dtype=torch.float16)
        return embeds, pooled

    def denoise(self, embeds, *, seed: int, steps: int, width: int, height: int,
                step_cb=None):
        prompt_embeds, pooled = embeds
        self.scheduler.set_timesteps(steps, device=self.device)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        latents = torch.randn(latent_shape(width, height), generator=gen,
                              dtype=torch.float32)
        latents = (latents.to(device=self.device, dtype=torch.float16)
                   * self.scheduler.init_noise_sigma)

        time_ids_t = torch.tensor([time_ids(width, height)], device=self.device,
                                  dtype=torch.float16)
        for i, t in enumerate(self.scheduler.timesteps):
            t0 = time.perf_counter()
            # scale_model_input is for the UNet only; scheduler.step must operate
            # on the actual sample (diffusers SDXL ref keeps these separate).
            model_input = self.scheduler.scale_model_input(latents, t)
            eps = self.unet(model_input, t, encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled,
                                               "time_ids": time_ids_t},
                            return_dict=False)[0]
            latents = self.scheduler.step(eps, t, latents, return_dict=False)[0]
            latents = latents.to(torch.float16)  # euler promotes to fp32
            if step_cb:
                step_cb(i, time.perf_counter() - t0)
        return (latents,)

    def decode(self, latents) -> Image.Image:
        z = latents[0] if isinstance(latents, tuple) else latents
        vae_dtype = next(self.vae.parameters()).dtype
        with torch.no_grad():
            dec = self.vae.decode(z.to(vae_dtype) / self.vae.config.scaling_factor,
                                  return_dict=False)[0]
        arr = ((dec.float().clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)
        return Image.fromarray(arr[0].permute(1, 2, 0).cpu().numpy())