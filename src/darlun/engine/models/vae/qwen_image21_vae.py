"""Qwen-Image-2.1 VAE — Wan-family causal 3D KL-VAE, residual variant (DESIGN.md §4.3).

Ground truth: diffusers 0.43 ``AutoencoderKLQwenImage21``
(models/autoencoders/autoencoder_kl_qwenimage21.py). The official
Qwen/Qwen-Image-2.1 repo ships this VAE in diffusers format
(vae/diffusion_pytorch_model.safetensors), so parameter names are kept
diffusers-compatible for identity loading.

What sets 2.1 apart from the Qwen-Image (1.0) VAE port (qwen_image_vae.py)
— every item below is mirrored from the 2.1 diffusers source, not
extrapolated from 1.0:

* ``is_residual=True`` architecture (the real config's default): each
  encoder level is a ``ResidualDownBlock`` (avg-pool shortcut + resnets +
  strided conv) and each decoder level a ``ResidualUpBlock`` (dup-up
  shortcut + resnets + upsampler). 1.0 used plain resnets + standalone
  resample blocks with no shortcut path.
* The decoder has its own base width: ``decoder_base_dim=144`` vs
  ``base_dim=96`` for the encoder.
* ``CausalConv3d`` is a Conv2d subclass that folds the single frame away —
  checkpoint conv weights are 2D (no temporal kernel dim), unlike 1.0's
  Conv3d-based causal convs.
* 4-channel (RGBA) I/O: ``in_channels=out_channels=4``. The 2.1 pipeline
  converts condition images to RGBA before ``vae.encode``; decode emits RGBA.
* ``dim_mult=[1,2,4,8,8]`` → 4 spatial downsamples → 16x spatial
  compression (config ``scale_factor_spatial=16``), ``z_dim=64``.

Scope (M0 — image path): single-frame (T=1) encode/decode. No feat_cache
(video streaming), no tiling, no slicing, no patchify — the real config has
``patch_size=null`` and the constructor raises if asked otherwise (video
frames need the cache for temporal causality; that lands with video support).
For T=1 the diffusers feat_cache code paths are numerically identical to the
no-cache path: every cache slot is empty on the first chunk, so the cache
branches only run bookkeeping (clone/store) and the 3D ``time_conv`` modules
are never invoked — omitting them changes nothing for images. They are still
constructed so the state dict stays checkpoint-identical.

Decode mirrors diffusers' single-frame ``_decode``: ``post_quant_conv`` then
decoder with ``first_chunk=True``, which makes every ``DupUp3D`` drop its
first (causally-invalid) temporal frame — for T=1 that slice is what keeps
the output at one frame. ``decode`` clamps to [-1, 1] like diffusers.

Latent normalization (latents_mean/std, 64 values = z_dim) is pipeline-level
in diffusers (pipeline_qwenimage21.py: decode input = z * std + mean);
exposed here as plain config values, never parameters.
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("darlun.engine.vae")


# ---------------------------------------------------------------------------
# Latent normalization constants — exact defaults from
# Qwen/Qwen-Image-2.1 vae/config.json (64 values = z_dim). Pipeline-level
# data; stored as plain lists on the model, never parameters.
# ---------------------------------------------------------------------------

_LATENTS_MEAN: tuple[float, ...] = (
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
)

_LATENTS_STD: tuple[float, ...] = (
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791,
    3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467,
    3.9037, 3.2947, 5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.055, 5.5614, 4.2963, 4.408, 3.4959,
    3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
)


# ---------------------------------------------------------------------------
# Primitives — diffusers AutoencoderKLQwenImage21 semantics, mirrored exactly
# ---------------------------------------------------------------------------


class CausalConv3d(nn.Conv2d):
    """diffusers QwenImage21CausalConv3d: Conv2d with the frame folded away.

    The 2.1 image-specialized "3D" conv is a Conv2d: ``forward`` squeezes the
    temporal dim, applies spatial (causal) padding via F.pad, runs the 2D
    conv, and unsqueezes again. Checkpoint weights are therefore 2D kernels.
    It cannot take a feature cache (video streaming is v2+).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride, padding)
        # F.pad order for (N, C, H, W): (W_left, W_right, H_top, H_bottom)
        self._padding = (self.padding[1], self.padding[1], self.padding[0], self.padding[0])
        self.padding = (0, 0)

    def forward(self, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
        if cache_x is not None:
            raise ValueError(
                "This convolution is the image specialization of Wan's causal 3D one: it folds the single frame away "
                "and has no temporal context to prepend, so it cannot take a feature cache."
            )
        x = x.squeeze(2)  # Remove the temporal dimension
        x = F.pad(x, list(self._padding))
        x = super().forward(x)
        x = x.unsqueeze(2)  # Add the temporal dimension back
        return x


class RMSNormGamma(nn.Module):
    """diffusers QwenImage21RMS_norm: F.normalize-based, ``gamma``-named parameter.

    Same variant as the 1.0 VAE (Wan-family): parameter is ``gamma`` (not
    ``weight``), normalization is L2-normalize-then-scale-by-sqrt(dim) —
    *not* the variance formula used by transformer/text-encoder RMS norms.
    ``images=False`` → gamma shape (dim, 1, 1, 1); ``images=True`` →
    (dim, 1, 1).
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
    """nn.Upsample with fp32 upcast (diffusers QwenImage21Upsample)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    """diffusers QwenImage21Resample — 2D resample paths only (image scope).

    The 3D modes construct ``time_conv`` (state-dict identity with the
    official checkpoint) but never invoke it on the image path: diffusers
    only uses time_conv inside ``feat_cache is not None`` branches (video).

    ``upsample_out_dim`` defaults to ``dim // 2`` (1.0 behavior); the 2.1
    residual decoder passes ``out_dim`` explicitly so the upsampler keeps
    channels constant.
    """

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (1, 1), padding=(0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(dim, dim, (1, 1), stride=(1, 1), padding=(0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.size()
        # image path: skip all feat_cache branches (they are no-ops for T=1)
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        return x


class AvgDown3D(nn.Module):
    """diffusers QwenImage21AvgDown3D — parameter-free average-pool shortcut.

    Folds ``factor_t`` temporal and ``factor_s`` spatial groups into channels,
    then averages each ``group_size``-wide group back down to one channel.
    The temporal padding is causal (pad in front), so for T=1 the shortcut
    averages the real frame with zeros — mirroring the oracle exactly.
    """

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        factor = factor_t * factor_s * factor_s
        if in_channels * factor % out_channels != 0:
            raise ValueError(
                f"`in_channels` ({in_channels}) times the downsampling factor ({factor}) must be divisible by "
                f"`out_channels` ({out_channels})."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor
        self.group_size = in_channels * factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        # F.pad order for (N, C, T, H, W): (W_l, W_r, H_t, H_b, T_front, T_back)
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x


class DupUp3D(nn.Module):
    """diffusers QwenImage21DupUp3D — parameter-free duplicated-channel shortcut.

    Inverse of AvgDown3D: repeats channels, unfolds temporal/spatial factors.
    ``first_chunk=True`` drops the first ``factor_t - 1`` temporal frames —
    the causal trick diffusers' single-frame decode relies on (the dropped
    frame would only have come from a nonexistent past).
    """

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s
        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class ResidualBlock(nn.Module):
    """diffusers QwenImage21ResidualBlock (no-cache path)."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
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
    """diffusers QwenImage21AttentionBlock: single-head spatial attention per frame."""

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
    """diffusers QwenImage21MidBlock: resnet, then (attention, resnet) pairs."""

    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1) -> None:
        super().__init__()
        self.dim = dim
        resnets = [ResidualBlock(dim, dim, dropout)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(AttentionBlock(dim))
            resnets.append(ResidualBlock(dim, dim, dropout))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            x = attn(x)
            x = resnet(x)
        return x


class ResidualDownBlock(nn.Module):
    """diffusers QwenImage21ResidualDownBlock — 2.1 encoder level (is_residual).

    ``num_res_blocks`` resnets (first maps in_dim→out_dim, rest out_dim→out_dim),
    then an optional strided ``downsampler``, added to the parameter-free
    ``AvgDown3D`` shortcut of the block input.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        num_res_blocks: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + self.avg_shortcut(x_copy)


class ResidualUpBlock(nn.Module):
    """diffusers QwenImage21ResidualUpBlock — 2.1 decoder level (is_residual).

    ``num_res_blocks + 1`` resnets, then an optional ``upsampler`` (keeps
    channels constant via ``upsample_out_dim=out_dim``), added to the
    parameter-free ``DupUp3D`` shortcut of the block input. ``first_chunk``
    is forwarded to the shortcut (drops the causally-invalid first frame).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
        else:
            self.avg_shortcut = None

        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        if up_flag:
            upsample_mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = Resample(out_dim, mode=upsample_mode, upsample_out_dim=out_dim)
        else:
            self.upsampler = None

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsampler is not None:
            x = self.upsampler(x)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)
        return x


class UpBlock(nn.Module):
    """diffusers QwenImage21UpBlock — non-residual decoder level (is_residual=False)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([Resample(out_dim, mode=upsample_mode)])

    def forward(self, x: torch.Tensor, first_chunk: bool | None = None) -> torch.Tensor:
        # first_chunk accepted for interface parity with ResidualUpBlock (the
        # oracle's UpBlock takes it and ignores it — no shortcut to trim).
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------


class Encoder3d(nn.Module):
    """diffusers QwenImage21Encoder3d (no-cache path).

    With ``is_residual=True`` (the real config) each level is a
    ``ResidualDownBlock``; the last level (i == len(dim_mult) - 1) never
    downsamples and its temporal flag is forced False.
    """

    def __init__(
        self,
        in_channels: int = 3,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True, True),
        dropout: float = 0.0,
        is_residual: bool = True,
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

        self.conv_in = CausalConv3d(in_channels, dims[0], 3, padding=1)

        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if is_residual:
                self.down_blocks.append(
                    ResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(ResidualBlock(in_dim, out_dim, dropout))
                    if scale in self.attn_scales:
                        self.down_blocks.append(AttentionBlock(out_dim))
                    in_dim = out_dim
                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(Resample(out_dim, mode=mode))
                    scale /= 2.0

        self.mid_block = MidBlock(out_dim, dropout, num_layers=1)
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


class Decoder3d(nn.Module):
    """diffusers QwenImage21Decoder3d (no-cache path).

    ``dim`` is the DECODER base width (2.1: ``decoder_base_dim``, 144 vs the
    encoder's 96). With ``is_residual=True`` each level is a
    ``ResidualUpBlock`` and the non-residual ``in_dim //= 2`` shrink does NOT
    apply. ``first_chunk`` is threaded to the up blocks (image decode always
    passes True — diffusers' single-frame ``_decode`` does the same).
    """

    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: Sequence[int] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_upsample: Sequence[bool] = (False, True, True, True),
        dropout: float = 0.0,
        out_channels: int = 3,
        is_residual: bool = True,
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

        self.conv_in = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.mid_block = MidBlock(dims[0], dropout, num_layers=1)

        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0 and not is_residual:
                in_dim = in_dim // 2
            up_flag = i != len(dim_mult) - 1
            upsample_mode = None
            if up_flag:
                upsample_mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
            if is_residual:
                up_block = ResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                )
            else:
                up_block = UpBlock(in_dim, out_dim, num_res_blocks, dropout, upsample_mode)
            self.up_blocks.append(up_block)

        self.norm_out = RMSNormGamma(out_dim, images=False)
        self.conv_out = CausalConv3d(out_dim, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, first_chunk=first_chunk)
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


class QwenImage21VAE(nn.Module):
    """Qwen-Image-2.1 VAE (Wan-family causal 3D KL-VAE, residual variant), image path.

    Config defaults mirror the official Qwen/Qwen-Image-2.1 vae/config.json:
    base_dim=96, decoder_base_dim=144, z_dim=64, dim_mult=[1,2,4,8,8],
    num_res_blocks=2, temperal_downsample=[False,True,True,True],
    is_residual=True, in/out_channels=4 (RGBA), spatial compression 16x,
    temporal compression 8x (scale_factor_temporal).

    Input/output convention: 5D tensors (B, C, 1, H, W) with T=1 for images;
    C=4 (RGBA) for the real config. ``decode`` clamps to [-1, 1] like
    diffusers' _decode. Latent normalization (latents_mean/std) is applied by
    the pipeline layer, not here (mirrors diffusers).
    """

    def __init__(
        self,
        base_dim: int = 96,
        decoder_base_dim: int | None = 144,
        z_dim: int = 64,
        dim_mult: Sequence[int] = (1, 2, 4, 8, 8),
        num_res_blocks: int = 2,
        attn_scales: Sequence[float] = (),
        temperal_downsample: Sequence[bool] = (False, True, True, True),
        dropout: float = 0.0,
        latents_mean: Sequence[float] = _LATENTS_MEAN,
        latents_std: Sequence[float] = _LATENTS_STD,
        is_residual: bool = True,
        in_channels: int = 4,
        out_channels: int = 4,
        patch_size: int | None = None,
        scale_factor_temporal: int | None = 8,
        scale_factor_spatial: int | None = None,
    ) -> None:
        super().__init__()
        if patch_size is not None:
            raise NotImplementedError(
                "QwenImage21VAE image path does not support patch_size != None "
                "(the real config has patch_size=null); patchify/unpatchify is out of M0 scope."
            )
        if decoder_base_dim is None:
            decoder_base_dim = base_dim

        self.z_dim = z_dim
        self.temperal_downsample = list(temperal_downsample)
        self.temperal_upsample = list(temperal_downsample)[::-1]

        self.encoder = Encoder3d(
            in_channels=in_channels,
            dim=base_dim,
            z_dim=z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=self.temperal_downsample,
            dropout=dropout,
            is_residual=is_residual,
        )
        self.quant_conv = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.post_quant_conv = CausalConv3d(z_dim, z_dim, 1)

        self.decoder = Decoder3d(
            dim=decoder_base_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_upsample=self.temperal_upsample,
            dropout=dropout,
            out_channels=out_channels,
            is_residual=is_residual,
        )

        # diffusers stores the config value verbatim; when absent we compute
        # it — the encoder downsamples 2**(len(dim_mult)-1) times, which
        # equals the real config's scale_factor_spatial=16 (and the tiny
        # configs used in tests).
        if scale_factor_spatial is None:
            scale_factor_spatial = 2 ** (len(self.encoder.dim_mult) - 1)
        self.spatial_compression_ratio = scale_factor_spatial
        self.scale_factor_temporal = scale_factor_temporal

        # tiled decode (diffusers): bounds decoder activation memory for large
        # images. Off by default; enable_tiling() turns it on and it only
        # triggers when the latent exceeds the tile size.
        self.use_tiling = False
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_stride_height = 192
        self.tile_sample_stride_width = 192

        # pipeline-level normalization config (plain values, never parameters)
        self.latents_mean = list(latents_mean)
        self.latents_std = list(latents_std)

    @staticmethod
    def _default_latents_mean():
        return _LATENTS_MEAN

    @staticmethod
    def _default_latents_std():
        return _LATENTS_STD

    @classmethod
    def from_config_dict(cls, config: dict) -> "QwenImage21VAE":
        """Build from the official Qwen/Qwen-Image-2.1 vae/config.json dict."""
        return cls(
            base_dim=config.get("base_dim", 96),
            decoder_base_dim=config.get("decoder_base_dim", 144),
            z_dim=config.get("z_dim", 64),
            dim_mult=config.get("dim_mult", (1, 2, 4, 8, 8)),
            num_res_blocks=config.get("num_res_blocks", 2),
            attn_scales=config.get("attn_scales", ()),
            temperal_downsample=config.get("temperal_downsample", (False, True, True, True)),
            dropout=config.get("dropout", 0.0),
            latents_mean=config.get("latents_mean", _LATENTS_MEAN),
            latents_std=config.get("latents_std", _LATENTS_STD),
            is_residual=config.get("is_residual", True),
            in_channels=config.get("in_channels", 4),
            out_channels=config.get("out_channels", 4),
            patch_size=config.get("patch_size"),
            scale_factor_temporal=config.get("scale_factor_temporal", 8),
            scale_factor_spatial=config.get("scale_factor_spatial"),
        )

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        """(B, C, 1, H, W) image -> posterior over (B, z_dim, 1, H/r, W/r) latents.

        r = spatial_compression_ratio (16 for the real config).
        """
        if x.dim() != 5 or x.shape[2] != 1:
            raise ValueError(f"image-path encode expects (B, C, 1, H, W); got {tuple(x.shape)}")
        return DiagonalGaussianDistribution(self.quant_conv(self.encoder(x)))

    def enable_tiling(
        self,
        tile_sample_min_height: int = 256,
        tile_sample_min_width: int = 256,
        tile_sample_stride_height: int = 192,
        tile_sample_stride_width: int = 192,
    ) -> None:
        """Enable tiled decoding (bounds activation memory for large images)."""
        self.use_tiling = True
        self.tile_sample_min_height = tile_sample_min_height
        self.tile_sample_min_width = tile_sample_min_width
        self.tile_sample_stride_height = tile_sample_stride_height
        self.tile_sample_stride_width = tile_sample_stride_width

    def disable_tiling(self) -> None:
        self.use_tiling = False

    def blend_v(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        blend_extent = min(a.shape[-2], b.shape[-2], blend_extent)
        # cosine crossfade over the blend band: zero slope at both ends hides the
        # tile seam far better than diffusers' linear ramp (and it is vectorised,
        # so no per-row Python loop)
        t = torch.linspace(0, 1, blend_extent, device=a.device)
        w = (0.5 - 0.5 * torch.cos(t * torch.pi)).to(dtype=a.dtype).view(1, 1, 1, blend_extent, 1)
        b[:, :, :, :blend_extent, :] = (
            a[:, :, :, -blend_extent:, :] * (1 - w) + b[:, :, :, :blend_extent, :] * w
        )
        return b

    def blend_h(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        blend_extent = min(a.shape[-1], b.shape[-1], blend_extent)
        t = torch.linspace(0, 1, blend_extent, device=a.device)
        w = (0.5 - 0.5 * torch.cos(t * torch.pi)).to(dtype=a.dtype).view(1, 1, 1, 1, blend_extent)
        b[:, :, :, :, :blend_extent] = (
            a[:, :, :, :, -blend_extent:] * (1 - w) + b[:, :, :, :, :blend_extent] * w
        )
        return b

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        """Diffusers tiled_decode (image path, T=1): split the latent into
        overlapping tiles, decode each separately, blend overlaps, stitch.
        The decoder runs tile-by-tile so activation memory stays tile-sized."""
        _, _, num_frames, height, width = z.shape
        sample_height = height * self.spatial_compression_ratio
        sample_width = width * self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio
        tile_sample_stride_height = self.tile_sample_stride_height
        tile_sample_stride_width = self.tile_sample_stride_width
        blend_height = self.tile_sample_min_height - tile_sample_stride_height
        blend_width = self.tile_sample_min_width - tile_sample_stride_width

        rows = []
        for i in range(0, height, tile_latent_stride_height):
            row = []
            for j in range(0, width, tile_latent_stride_width):
                time = []
                for k in range(num_frames):
                    tile = z[:, :, k : k + 1, i : i + tile_latent_min_height, j : j + tile_latent_min_width]
                    tile = self.post_quant_conv(tile)
                    decoded = self.decoder(tile, first_chunk=(k == 0))
                    time.append(decoded)
                row.append(torch.cat(time, dim=2))
            rows.append(row)

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend_v(rows[i - 1][j], tile, blend_height)
                if j > 0:
                    tile = self.blend_h(row[j - 1], tile, blend_width)
                result_row.append(tile[:, :, :, :tile_sample_stride_height, :tile_sample_stride_width])
            result_rows.append(torch.cat(result_row, dim=-1))
        dec = torch.cat(result_rows, dim=3)[:, :, :, :sample_height, :sample_width]
        return torch.clamp(dec, min=-1.0, max=1.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """(B, z_dim, 1, h, w) latents -> (B, C, 1, H, W) image clamped to [-1, 1].

        ``first_chunk=True`` mirrors diffusers' single-frame _decode: every
        DupUp3D shortcut drops its causally-invalid first temporal frame.
        Tiles when enabled and the latent exceeds the tile size.
        """
        if z.dim() != 5 or z.shape[2] != 1:
            raise ValueError(f"image-path decode expects (B, z_dim, 1, h, w); got {tuple(z.shape)}")
        _, _, num_frame, height, width = z.shape
        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        if self.use_tiling and (width > tile_latent_min_width or height > tile_latent_min_height):
            return self.tiled_decode(z)
        out = self.decoder(self.post_quant_conv(z), first_chunk=True)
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
