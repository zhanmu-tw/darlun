"""Qwen-Image VAE — Wan-family causal 3D KL-VAE (DESIGN.md §4.3).

Ground truth: diffusers 0.43 ``AutoencoderKLQwenImage``
(models/autoencoders/autoencoder_kl_qwenimage.py). The official
Qwen/Qwen-Image repo ships this VAE in diffusers format
(vae/diffusion_pytorch_model.safetensors), so parameter names are kept
diffusers-compatible for identity loading.

Scope (M0 — image path): single-frame (T=1) encode/decode. No feat_cache
(video streaming), no tiling (blend-approximate), no slicing — all v2+/M5.
The feat_cache code paths in diffusers are numerically identical to the
no-cache path for T=1 (the first chunk always pads causally from zeros and
the cache is only consumed by later chunks), so omitting them changes
nothing for images. Video frames need the cache for temporal causality —
that lands with video support (DESIGN.md §1 non-goals).

Latent normalization (latents_mean/std) is pipeline-level in diffusers
(pipeline_qwenimage.py: decode input = z * std + mean); exposed here as
plain config values, never parameters.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Primitives — diffusers AutoencoderKLQwenImage semantics, mirrored exactly
# ---------------------------------------------------------------------------


class CausalConv3d(nn.Conv3d):
    """Conv3d with causal padding on the time axis (2*pad in front, 0 behind).

    Image path: no cache_x (video streaming is v2+).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, padding)
        # F.pad order for (N, C, T, H, W): (W_l, W_r, H_t, H_b, T_front, T_back)
        self._padding = (
            self.padding[2], self.padding[2],
            self.padding[1], self.padding[1],
            2 * self.padding[0], 0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, list(self._padding)))


class RMSNormGamma(nn.Module):
    """diffusers QwenImageRMS_norm: F.normalize-based, ``gamma``-named parameter.

    Note the parameter is ``gamma`` (not ``weight``) and the normalization is
    L2-normalize-then-scale-by-sqrt(dim) — *not* the variance formula used by
    the transformer/text-encoder RMS norms.
    """

    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        needs_fp32_normalize = x.dtype in (torch.float16, torch.bfloat16) or any(
            t in str(x.dtype) for t in ("float4_", "float8_")
        )
        normalized = F.normalize(
            x.float() if needs_fp32_normalize else x,
            dim=(1 if self.channel_first else -1),
        ).to(x.dtype)
        return normalized * self.scale * self.gamma + self.bias


class Upsample(nn.Upsample):
    """nn.Upsample with fp32 upcast (diffusers QwenImageUpsample)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    """diffusers QwenImageResample — 2D resample paths only (image scope).

    The 3D modes construct ``time_conv`` (state-dict identity with the official
    checkpoints) but never invoke it on the image path: diffusers only uses
    time_conv inside ``feat_cache is not None`` branches (video).
    """

    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.size()
        # image path: skip all feat_cache branches (they are no-ops for T=1)
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        return x


class ResidualBlock(nn.Module):
    """diffusers QwenImageResidualBlock (no-cache path)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
        non_linearity: str = "silu",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        # diffusers get_activation("silu") == nn.SiLU (ACT2FN mapping, verified)
        self.nonlinearity = nn.SiLU()
        self.norm1 = RMSNormGamma(in_dim, images=False)
        self.conv1 = CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNormGamma(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        x = self.norm1(x)
        x = self.nonlinearity(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.nonlinearity(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return x + h


class AttentionBlock(nn.Module):
    """diffusers QwenImageAttentionBlock: single-head spatial attention per frame."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = RMSNormGamma(dim)  # images=True default -> gamma (dim, 1, 1)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        batch_size, channels, time, height, width = x.size()

        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
        x = self.norm(x)

        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch_size * time, 1, channels * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)

        x = F.scaled_dot_product_attention(q, k, v)

        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * time, channels, height, width)
        x = self.proj(x)
        x = x.view(batch_size, time, channels, height, width)
        x = x.permute(0, 2, 1, 3, 4)
        return x + identity


class MidBlock(nn.Module):
    """diffusers QwenImageMidBlock: resnet, then (attention, resnet) pairs."""

    def __init__(self, dim: int, dropout: float = 0.0, non_linearity: str = "silu", num_layers: int = 1) -> None:
        super().__init__()
        self.dim = dim
        resnets = [ResidualBlock(dim, dim, dropout, non_linearity)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(AttentionBlock(dim))
            resnets.append(ResidualBlock(dim, dim, dropout, non_linearity))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            x = attn(x)
            x = resnet(x)
        return x


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------


class Encoder3d(nn.Module):
    """diffusers QwenImageEncoder3d (no-cache path)."""

    def __init__(
        self,
        dim: int,
        z_dim: int,
        dim_mult: Sequence[int],
        num_res_blocks: int,
        attn_scales: Sequence[float],
        temperal_downsample: Sequence[bool],
        dropout: float,
        input_channels: int,
        non_linearity: str = "silu",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_downsample = list(temperal_downsample)
        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in [1] + list(dim_mult)]
        scale = 1.0

        self.conv_in = CausalConv3d(input_channels, dims[0], 3, padding=1)

        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in self.attn_scales:
                    self.down_blocks.append(AttentionBlock(out_dim))
                in_dim = out_dim
            if i != len(dim_mult) - 1:
                mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                self.down_blocks.append(Resample(out_dim, mode=mode))
                scale /= 2.0

        self.mid_block = MidBlock(out_dim, dropout, non_linearity, num_layers=1)
        self.norm_out = RMSNormGamma(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for layer in self.down_blocks:
            x = layer(x)
        x = self.mid_block(x)
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        x = self.conv_out(x)
        return x


class UpBlock(nn.Module):
    """diffusers QwenImageUpBlock: (num_res_blocks + 1) resnets + optional upsampler."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
        non_linearity: str = "silu",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock(current_dim, out_dim, dropout, non_linearity))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([Resample(out_dim, mode=upsample_mode)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class Decoder3d(nn.Module):
    """diffusers QwenImageDecoder3d (no-cache path)."""

    def __init__(
        self,
        dim: int,
        z_dim: int,
        dim_mult: Sequence[int],
        num_res_blocks: int,
        attn_scales: Sequence[float],
        temperal_upsample: Sequence[bool],
        dropout: float,
        input_channels: int,
        non_linearity: str = "silu",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = list(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = list(attn_scales)
        self.temperal_upsample = list(temperal_upsample)
        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]
        scale = 1.0 / 2 ** (len(dim_mult) - 2)

        self.conv_in = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0], dropout, non_linearity, num_layers=1)

        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_dim = in_dim // 2
            upsample_mode = None
            if i != len(dim_mult) - 1:
                upsample_mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
            self.up_blocks.append(
                UpBlock(in_dim, out_dim, num_res_blocks, dropout, upsample_mode, non_linearity)
            )
            if upsample_mode is not None:
                scale *= 2.0

        self.norm_out = RMSNormGamma(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, input_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x)
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        x = self.conv_out(x)
        return x


# ---------------------------------------------------------------------------
# Posterior
# ---------------------------------------------------------------------------


class DiagonalGaussianDistribution:
    """Minimal diffusers-compatible posterior: chunk(2) mean/logvar, clamp, mode/sample."""

    def __init__(self, parameters: torch.Tensor, deterministic: bool = False) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(
                self.mean, device=self.parameters.device, dtype=self.parameters.dtype
            )

    def mode(self) -> torch.Tensor:
        return self.mean

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        sample = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.parameters.device,
            dtype=self.parameters.dtype,
        )
        return self.mean + self.std * sample


# ---------------------------------------------------------------------------
# Main VAE
# ---------------------------------------------------------------------------


class QwenImageVAE(nn.Module):
    """Qwen-Image VAE (Wan-family causal 3D KL-VAE fine-tune), image path.

    Config defaults mirror the official Qwen/Qwen-Image vae/config.json:
    base_dim=96, z_dim=16, dim_mult=[1,2,4,4], num_res_blocks=2,
    temperal_downsample=[False, True, True], spatial compression 8x.

    Input/output convention: 5D tensors (B, C, T, H, W) with T=1 for images.
    ``decode`` clamps to [-1, 1] like diffusers' _decode. Latent
    normalization (latents_mean/std) is applied by the pipeline layer, not
    here (mirrors diffusers).
    """

    def __init__(
        self,
        base_dim: int = 96,
        z_dim: int = 16,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True),
        dropout: float = 0.0,
        input_channels: int = 3,
        latents_mean: Sequence[float] = (
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ),
        latents_std: Sequence[float] = (
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ),
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.temperal_downsample = list(temperal_downsample)
        self.temperal_upsample = list(temperal_downsample)[::-1]

        self.encoder = Encoder3d(
            base_dim, z_dim * 2, dim_mult, num_res_blocks, attn_scales,
            self.temperal_downsample, dropout, input_channels,
        )
        self.quant_conv = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.post_quant_conv = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            base_dim, z_dim, dim_mult, num_res_blocks, attn_scales,
            self.temperal_upsample, dropout, input_channels,
        )

        self.spatial_compression_ratio = 2 ** len(self.temperal_downsample)
        # pipeline-level normalization config (plain values, never parameters)
        self.latents_mean = list(latents_mean)
        self.latents_std = list(latents_std)

    @staticmethod
    def _default_latents_mean():
        return (
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        )

    @staticmethod
    def _default_latents_std():
        return (
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        )

    @classmethod
    def from_config_dict(cls, config: dict) -> "QwenImageVAE":
        """Build from the official vae/config.json dict."""
        return cls(
            base_dim=config.get("base_dim", 96),
            z_dim=config.get("z_dim", 16),
            dim_mult=config.get("dim_mult", (1, 2, 4, 4)),
            num_res_blocks=config.get("num_res_blocks", 2),
            attn_scales=config.get("attn_scales", ()),
            temperal_downsample=config.get("temperal_downsample", (False, True, True)),
            dropout=config.get("dropout", 0.0),
            input_channels=config.get("input_channels", 3),
            latents_mean=config.get("latents_mean", cls._default_latents_mean()),
            latents_std=config.get("latents_std", cls._default_latents_std()),
        )

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """(B, 3, 1, H, W) image -> posterior over (B, z_dim, 1, H/8, W/8) latents."""
        if x.dim() != 5 or x.shape[2] != 1:
            raise ValueError(f"image-path encode expects (B, C, 1, H, W); got {tuple(x.shape)}")
        return DiagonalGaussianDistribution(self.quant_conv(self.encoder(x)))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, z_dim, 1, h, w) latents -> (B, 3, 1, H, W) image clamped to [-1, 1]."""
        if z.dim() != 5 or z.shape[2] != 1:
            raise ValueError(f"image-path decode expects (B, z_dim, 1, h, w); got {tuple(z.shape)}")
        out = self.decoder(self.post_quant_conv(z))
        return torch.clamp(out, min=-1.0, max=1.0)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Reconstruction: encode -> posterior (mode or sample) -> decode."""
        posterior = self.encode(sample)
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z)