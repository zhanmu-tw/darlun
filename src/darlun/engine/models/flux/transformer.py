"""FLUX.3 Image Klein transformer — our port (KLEIN-PLAN.md §3.1).

Ground truth: diffusers ``main`` ``Flux3Transformer2DModel``
(models/transformers/transformer_flux3.py), verified bit-exact against the
oracle on tiny random weights (tests/t1_arch). The distilled klein checkpoint
is the first target: ``flow_map=True`` (16 steps, no CFG); ``flow_map=False``
is the later base checkpoint (50 steps + CFG).

Architecture vs the Qwen-Image-2.1 transformer already in this repo:

- Three token modes share one joint sequence — noisy image tokens
  (``hidden_states``), optional VAE-encoded reference-image tokens
  (``image_cond_hidden_states``), and the text context
  (``encoder_hidden_states``, stacked Qwen3-VL hidden states, 20480 = 8 x 2560).
- Per-mode transformer blocks (``txt_mode_blocks`` / ``mode_blocks.image`` /
  ``mode_blocks.image_cond``), then joint single blocks over
  ``[text | image | ref]`` — **fully bidirectional, no causal mask anywhere**
  (``attn_mask=None`` → flash/sdpa backend).
- **Parallel attention + FFN** (NOT serial): ``h = norm(x); h = (1+scale)*h +
  shift; out = attn(h) + ffn(h); x = x + gate*out``.
- Modulation is per-token and per-mode: image tokens at the flow timestep,
  text/reference tokens at timestep 0. ``Flux3Modulation`` = Linear(dim→3*dim)
  → ``(shift, scale, gate)``.
- 4-axis real RoPE (``Flux3PosEmbed``) over ``(t, h, w, l)`` position ids;
  ``get_1d_rotary_pos_embed(..., use_real=True, repeat_interleave_real=True,
  freqs_dtype=float64)``. NOT the Qwen 3-axis complex RoPE.
- QK-norm is **native** ``torch.nn.RMSNorm(dim_head, elementwise_affine=True)``
  applied on ``query.float()``/``key.float()`` (the reference uses nn.RMSNorm,
  not diffusers' RMSNorm — we mirror that exactly).
- ``Flux3AdaLayerNorm`` output norm has a **shift** term (unlike 2.1's
  scale-only output norm).
- A flow-map checkpoint additionally embeds the timestep each step jumps to
  (``target_timestep``) and adds it to every mode's modulation.

Scope: prefill only, no gradient checkpointing, no LoRA/attention processors.
Parameter names match diffusers exactly (identity keymap) so the single-file
modular checkpoint maps with zero renaming. Streaming (KLEIN-PLAN.md §5):
``mode_blocks.image.``, ``mode_blocks.image_cond.``, ``txt_mode_blocks.`` and
``single_transformer_blocks.`` are the stream prefixes; everything else stays
resident. ``pos_embed`` and ``time_proj`` hold no parameters (computed tables
built on CPU so meta-device construction survives).

Bit-exactness note: verified bit-exact vs diffusers ``main`` on tiny fp32 weights
(all three forward paths — distilled, base, image_cond). The reference declares
``_keep_in_fp32_modules = ["norm_q", "norm_k"]`` (QK-norm stays fp32 when the
model is loaded in bf16); replicating that at load time is a bf16-golden
follow-up (needs the gated checkpoint) — the fp32 oracle path is unaffected.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# timestep / rotary embeddings — diffusers models.embeddings, verbatim
# ---------------------------------------------------------------------------


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
) -> torch.Tensor:
    """diffusers get_timestep_embedding (cos/sin sinusoidal embedding).

    The FLUX.3 config uses ``flip_sin_to_cos=True, downscale_freq_shift=0``:
    the exponent is divided by ``half_dim`` (not ``half_dim - 1``) and the
    output is cos-first.
    """
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)

    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class Timesteps(nn.Module):
    """diffusers Timesteps(num_channels, flip_sin_to_cos=True, downscale_freq_shift=0).

    No parameters; the sinusoidal table is computed per call (float32 out).
    """

    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float, scale: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift
        self.scale = scale

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
            scale=self.scale,
        )


class TimestepEmbedding(nn.Module):
    """diffusers TimestepEmbedding (bias-free linear_1 → SiLU → bias-free linear_2)."""

    def __init__(self, in_channels: int, time_embed_dim: int, sample_proj_bias: bool = True):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, sample_proj_bias)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, sample_proj_bias)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        sample = self.linear_2(sample)
        return sample


def get_1d_rotary_pos_embed(
    dim: int,
    pos: torch.Tensor,
    theta: float = 10000.0,
    repeat_interleave_real: bool = True,
    freqs_dtype=torch.float32,
):
    """diffusers get_1d_rotary_pos_embed, ``use_real=True`` path.

    FLUX.3 calls it with ``use_real=True, repeat_interleave_real=True,
    freqs_dtype=float64`` (the ``maybe_adjust_dtype_for_device(float64, ...)``
    result on CPU/CUDA). Returns ``(cos, sin)`` each ``(S, dim)`` float32.
    """
    assert dim % 2 == 0

    theta = theta
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=pos.device) / dim))
    freqs = torch.outer(pos, freqs)
    freqs_cos = freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
    freqs_sin = freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
    return freqs_cos, freqs_sin


def apply_rotary_emb(x: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor], sequence_dim: int = 2) -> torch.Tensor:
    """diffusers apply_rotary_emb, ``use_real=True, use_real_unbind_dim=-1`` path.

    ``x``: (B, S, H, D). FLUX.3 attention calls with ``sequence_dim=1``.
    """
    cos, sin = freqs_cis  # [S, D]
    if sequence_dim == 2:
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    elif sequence_dim == 1:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    else:
        raise ValueError(f"`sequence_dim={sequence_dim}` but should be 1 or 2.")

    cos, sin = cos.to(x.device), sin.to(x.device)

    x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)

    compute_dtype = torch.promote_types(torch.float32, cos.dtype)
    cos, sin = cos.to(compute_dtype), sin.to(compute_dtype)
    out = (x * cos + x_rotated * sin).to(x.dtype)
    return out


# ---------------------------------------------------------------------------
# FFN / modulation / attention
# ---------------------------------------------------------------------------


class Flux3SwiGLU(nn.Module):
    """diffusers Flux3SwiGLU: ``silu(x[..., :half]) * x[..., half:]``, no params."""

    def __init__(self):
        super().__init__()
        self.gate_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return self.gate_fn(x[..., :half]) * x[..., half:]


class Flux3FeedForward(nn.Module):
    """diffusers Flux3FeedForward: ``linear_in(dim→2*inner)`` → SwiGLU → ``linear_out(inner→dim)``."""

    def __init__(self, dim: int, dim_out: int | None = None, mult: float = 3.0, inner_dim: int | None = None,
                 bias: bool = False):
        super().__init__()
        if inner_dim is None:
            inner_dim = int(dim * mult)
        dim_out = dim_out or dim
        self.linear_in = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.act_fn = Flux3SwiGLU()
        self.linear_out = nn.Linear(inner_dim, dim_out, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_out(self.act_fn(self.linear_in(x)))


class Flux3Modulation(nn.Module):
    """diffusers Flux3Modulation: Linear(dim→3*dim) → ``(shift, scale, gate)``.

    The activation (SiLU) is applied once by the caller, so this module only
    holds the projection (the per-mode and joint heads share one activation).
    """

    def __init__(self, dim: int, bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 3, bias=bias)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return self.linear(temb)


class Flux3Attention(nn.Module):
    """diffusers Flux3Attention: bias-free QKV, native RMSNorm QK-norm, RoPE, no mask.

    ``to_out = [Linear(bias=False), Dropout(0)]``. The forward inlines the
    default ``Flux3AttnProcessor`` (no LoRA/processor swapping in this port).
    """

    def __init__(self, query_dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, eps: float = 1e-6):
        super().__init__()
        self.head_dim = dim_head
        self.inner_dim = dim_head * heads
        self.query_dim = query_dim
        self.heads = heads
        self.dropout = dropout
        self.use_bias = False

        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(query_dim, self.inner_dim, bias=False)

        # reference uses native torch.nn.RMSNorm here (NOT diffusers' RMSNorm)
        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=True)

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(self.inner_dim, query_dim, bias=False))
        self.to_out.append(nn.Dropout(dropout))

    def forward(
        self,
        hidden_states: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))

        query = self.norm_q(query.float())
        key = self.norm_k(key.float())

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        query, key = query.to(value.dtype), key.to(value.dtype)

        # dispatch_attention_fn default backend: permute to (B, H, S, D), plain
        # SDPA (attn_mask=None, is_causal=False, default scale), permute back.
        hidden_states = F.scaled_dot_product_attention(
            query.permute(0, 2, 1, 3),
            key.permute(0, 2, 1, 3),
            value.permute(0, 2, 1, 3),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
        ).permute(0, 2, 1, 3)

        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)
        hidden_states = self.to_out[0](hidden_states)
        return self.to_out[1](hidden_states)


class Flux3ModeTransformerBlock(nn.Module):
    """diffusers Flux3ModeTransformerBlock: parallel attention + FFN, one mode."""

    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int,
                 mlp_ratio: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux3Attention(query_dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps)
        self.ff = Flux3FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb_mod: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)

        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

        attn_output = self.attn(hidden_states=norm_hidden_states, image_rotary_emb=image_rotary_emb)
        ff_output = self.ff(norm_hidden_states)

        return hidden_states + mod_gate * (attn_output + ff_output)


class Flux3SingleTransformerBlock(nn.Module):
    """diffusers Flux3SingleTransformerBlock: joint [text | content] attn+FFN.

    Concatenates ``[norm(encoder), norm(content)]``, one joint attention+FFN,
    then splits back with separate per-token modulation for text vs content.
    """

    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int,
                 mlp_ratio: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = Flux3Attention(query_dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps)
        self.ff = Flux3FeedForward(dim=dim, dim_out=dim, mult=mlp_ratio)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod: torch.Tensor,
        temb_mod_context: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim=-1)
        c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim=-1)

        norm_hidden_states = self.norm(hidden_states)
        norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

        norm_encoder_hidden_states = self.norm(encoder_hidden_states)
        norm_encoder_hidden_states = (1 + c_mod_scale) * norm_encoder_hidden_states + c_mod_shift

        combined = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)

        attn_output = self.attn(hidden_states=combined, image_rotary_emb=image_rotary_emb)
        ff_output = self.ff(combined)
        output = attn_output + ff_output

        context_output, content_output = torch.split(
            output, [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim=1
        )
        encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output
        hidden_states = hidden_states + mod_gate * content_output

        return encoder_hidden_states, hidden_states


class Flux3PosEmbed(nn.Module):
    """diffusers Flux3PosEmbed: 4-axis real RoPE (t, h, w, l), no parameters.

    ``ids``: (S, 4) float position ids. For each axis, real rotary embeddings
    are computed at ``freqs_dtype=float64`` and concatenated along the last dim
    to ``(cos, sin)`` each (S, 128) for the 4x32 config.
    """

    def __init__(self, theta: int, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos_out = []
        sin_out = []
        pos = ids.float()
        # float64 on CPU/CUDA (the reference's maybe_adjust_dtype_for_device
        # only downcasts to float32 on mps, which we don't target).
        freqs_dtype = torch.float64
        for i in range(len(self.axes_dim)):
            cos, sin = get_1d_rotary_pos_embed(
                self.axes_dim[i],
                pos[..., i],
                theta=self.theta,
                repeat_interleave_real=True,
                freqs_dtype=freqs_dtype,
            )
            cos_out.append(cos)
            sin_out.append(sin)
        freqs_cos = torch.cat(cos_out, dim=-1).to(ids.device)
        freqs_sin = torch.cat(sin_out, dim=-1).to(ids.device)
        return freqs_cos, freqs_sin


class Flux3AdaLayerNorm(nn.Module):
    """diffusers Flux3AdaLayerNorm: ``norm(x)*(1+scale) + shift`` (HAS a shift)."""

    def __init__(self, dim: int, eps: float = 1e-6, bias: bool = False):
        super().__init__()
        self.act_fn = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2, bias=bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.act_fn(temb))
        scale, shift = torch.chunk(emb, 2, dim=-1)
        return self.norm(hidden_states) * (1 + scale) + shift


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


class Flux3Transformer(nn.Module):
    """FLUX.3 single-stream transformer (5+5+5 mode blocks, 28 joint blocks).

    Constructor defaults = the distilled klein checkpoint, except ``flow_map``
    (True for distilled / False for base).
    """

    def __init__(
        self,
        in_channels: int = 128,
        cond_in_channels: int = 128,
        num_layers: int = 5,
        num_single_layers: int = 28,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 20480,
        timestep_channels: int = 256,
        mlp_ratio: float = 3.0,
        axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32),
        rope_theta: int = 10000,
        eps: float = 1e-6,
        flow_map: bool = False,
    ):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels
        self.cond_in_channels = cond_in_channels
        in_channels_per_mode = {"image": in_channels, "image_cond": cond_in_channels}
        modes = list(in_channels_per_mode.keys())

        self.pos_embed = Flux3PosEmbed(theta=rope_theta, axes_dim=list(axes_dims_rope))

        self.time_proj = Timesteps(num_channels=timestep_channels, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.timestep_embedder = TimestepEmbedding(
            in_channels=timestep_channels, time_embed_dim=self.inner_dim, sample_proj_bias=False
        )
        self.target_timestep_embedder = (
            TimestepEmbedding(in_channels=timestep_channels, time_embed_dim=self.inner_dim, sample_proj_bias=False)
            if flow_map
            else None
        )

        self.early_stream_modulations = nn.ModuleDict(
            {name: Flux3Modulation(self.inner_dim, bias=False) for name in [*modes, "txt"]}
        )
        self.single_stream_modulations = nn.ModuleDict(
            {name: Flux3Modulation(self.inner_dim, bias=False) for name in [*modes, "txt"]}
        )

        self.x_embedders = nn.ModuleDict(
            {name: nn.Linear(channels, self.inner_dim, bias=False) for name, channels in in_channels_per_mode.items()}
        )
        self.context_embedder = nn.Linear(joint_attention_dim, self.inner_dim, bias=False)

        self.mode_blocks = nn.ModuleDict(
            {
                name: nn.ModuleList(
                    [
                        Flux3ModeTransformerBlock(
                            dim=self.inner_dim,
                            num_attention_heads=num_attention_heads,
                            attention_head_dim=attention_head_dim,
                            mlp_ratio=mlp_ratio,
                            eps=eps,
                        )
                        for _ in range(num_layers)
                    ]
                )
                for name in modes
            }
        )
        self.txt_mode_blocks = nn.ModuleList(
            [
                Flux3ModeTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                Flux3SingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                )
                for _ in range(num_single_layers)
            ]
        )

        self.norm_out = Flux3AdaLayerNorm(self.inner_dim, eps=eps)
        self.proj_out = nn.Linear(self.inner_dim, in_channels, bias=False)

        self.flow_map = flow_map

    @classmethod
    def from_config_dict(cls, config: dict) -> "Flux3Transformer":
        """Build from the FLUX.3 transformer config.json dict (identity keymap)."""
        return cls(
            in_channels=config.get("in_channels", 128),
            cond_in_channels=config.get("cond_in_channels", 128),
            num_layers=config.get("num_layers", 5),
            num_single_layers=config.get("num_single_layers", 28),
            attention_head_dim=config.get("attention_head_dim", 128),
            num_attention_heads=config.get("num_attention_heads", 24),
            joint_attention_dim=config.get("joint_attention_dim", 20480),
            timestep_channels=config.get("timestep_channels", 256),
            mlp_ratio=config.get("mlp_ratio", 3.0),
            axes_dims_rope=tuple(config.get("axes_dims_rope", (32, 32, 32, 32))),
            rope_theta=config.get("rope_theta", 10000),
            eps=config.get("eps", 1e-6),
            flow_map=config.get("flow_map", False),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        image_cond_hidden_states: torch.Tensor | None = None,
        image_cond_ids: torch.Tensor | None = None,
        target_timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predicts the velocity of the image tokens.

        ``hidden_states``: (B, img_seq, in_channels) packed noisy image tokens.
        ``encoder_hidden_states``: (B, txt_seq, joint_attention_dim) stacked
        Qwen3-VL hidden states. ``timestep``: (B,) flow timestep in [0, 1].
        ``img_ids``/``txt_ids``: (seq, 4) position ids (t, h, w, l).
        ``target_timestep``: (B,) required iff ``flow_map`` (the timestep this
        step jumps to; the pipeline passes ``0`` after the last step).
        """
        if image_cond_hidden_states is not None and image_cond_ids is None:
            raise ValueError("`image_cond_hidden_states` requires `image_cond_ids`.")
        if image_cond_hidden_states is None and image_cond_ids is not None:
            raise ValueError("`image_cond_ids` was passed without `image_cond_hidden_states`.")
        if (target_timestep is not None) != self.flow_map:
            raise ValueError("`target_timestep` is required by, and only by, a flow-map transformer (`flow_map=True`).")

        batch_size, image_seq_len = hidden_states.shape[:2]
        dtype = hidden_states.dtype

        # 1. timestep embeddings: image at `timestep`, text/ref at 0.
        image_temb = self.time_proj(timestep.to(dtype) * 1000)
        image_temb = self.timestep_embedder(image_temb.to(dtype))[:, None, :]
        zero_temb = self.time_proj(torch.zeros(batch_size, device=hidden_states.device, dtype=dtype))
        zero_temb = self.timestep_embedder(zero_temb.to(dtype))[:, None, :]
        if target_timestep is not None:
            target_temb = self.time_proj(target_timestep.to(dtype) * 1000)
            target_temb = self.target_timestep_embedder(target_temb.to(dtype))[:, None, :]
            image_temb = image_temb + target_temb
            zero_temb = zero_temb + target_temb
        image_temb = image_temb.expand(batch_size, image_seq_len, -1)
        zero_temb_act = F.silu(zero_temb)

        # 2. text context
        txt_temb_act = zero_temb_act.expand(batch_size, encoder_hidden_states.shape[1], -1)
        txt_early_mod = self.early_stream_modulations["txt"](txt_temb_act)
        txt_single_mod = self.single_stream_modulations["txt"](txt_temb_act)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        txt_rotary_emb = self.pos_embed(txt_ids)

        # 3. image tokens
        image_temb_act = F.silu(image_temb)
        image_early_mod = self.early_stream_modulations["image"](image_temb_act)
        image_single_mod = self.single_stream_modulations["image"](image_temb_act)
        hidden_states = self.x_embedders["image"](hidden_states)
        image_rotary_emb = self.pos_embed(img_ids)

        # 4. reference image tokens (optional)
        if image_cond_hidden_states is not None:
            cond_temb_act = zero_temb_act.expand(batch_size, image_cond_hidden_states.shape[1], -1)
            cond_early_mod = self.early_stream_modulations["image_cond"](cond_temb_act)
            cond_single_mod = self.single_stream_modulations["image_cond"](cond_temb_act)
            image_cond_hidden_states = self.x_embedders["image_cond"](image_cond_hidden_states)
            cond_rotary_emb = self.pos_embed(image_cond_ids)

        # 5. per-mode blocks (self-attention within each mode)
        for block in self.txt_mode_blocks:
            encoder_hidden_states = block(encoder_hidden_states, txt_early_mod, txt_rotary_emb)

        for block in self.mode_blocks["image"]:
            hidden_states = block(hidden_states, image_early_mod, image_rotary_emb)

        if image_cond_hidden_states is not None:
            for block in self.mode_blocks["image_cond"]:
                image_cond_hidden_states = block(image_cond_hidden_states, cond_early_mod, cond_rotary_emb)

        # 6. joint single blocks over [text | image | image_cond]
        if image_cond_hidden_states is not None:
            content_states = torch.cat([hidden_states, image_cond_hidden_states], dim=1)
            content_mod = torch.cat([image_single_mod, cond_single_mod], dim=1)
            joint_rotary_emb = (
                torch.cat([txt_rotary_emb[0], image_rotary_emb[0], cond_rotary_emb[0]], dim=0),
                torch.cat([txt_rotary_emb[1], image_rotary_emb[1], cond_rotary_emb[1]], dim=0),
            )
        else:
            content_states = hidden_states
            content_mod = image_single_mod
            joint_rotary_emb = (
                torch.cat([txt_rotary_emb[0], image_rotary_emb[0]], dim=0),
                torch.cat([txt_rotary_emb[1], image_rotary_emb[1]], dim=0),
            )

        for block in self.single_transformer_blocks:
            encoder_hidden_states, content_states = block(
                hidden_states=content_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod=content_mod,
                temb_mod_context=txt_single_mod,
                image_rotary_emb=joint_rotary_emb,
            )

        # 7. output: image tokens only (they sit first in the content sequence)
        hidden_states = content_states[:, :image_seq_len]
        hidden_states = self.norm_out(hidden_states, image_temb)
        return self.proj_out(hidden_states)
