"""VAE implementations (DESIGN.md §4.3)."""

from darlun.engine.models.vae.flux2_vae import Flux2VAE, patchify_latents, unpatchify_latents
from darlun.engine.models.vae.qwen_image_vae import DiagonalGaussianDistribution, QwenImageVAE

__all__ = ["DiagonalGaussianDistribution", "QwenImageVAE", "Flux2VAE", "patchify_latents", "unpatchify_latents"]