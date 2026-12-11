"""Qwen-Image transformer — our own implementation (DESIGN.md §4.1).

Ground truth: diffusers 0.43 ``QwenImageTransformer2DModel``
(diffusers/models/transformers/transformer_qwenimage.py). Parameter names are
kept diffusers-compatible so the original HF safetensors shards load with an
identity keymap, and the T1 oracle test can copy weights 1:1 and assert
bit-identical forwards.

Layout conventions (matching diffusers 0.43 "model layout"):
  - tokens are (B, S, D); attention q/k/v are (B, S, H, head_dim)
  - permuted to (B, H, S, head_dim) only at the SDPA call
  - joint attention concatenates [text, image] on the sequence dim

Scope (M0 — base Qwen-Image t2i forward): intentionally NOT implemented yet
(DESIGN.md milestones): zero_cond_t / modulate_index (CFG-distilled variants),
guidance embeds (distilled variants), controlnet residuals,
use_additional_t_cond, Layer3D RoPE (video), Qwen-Image 2.1 / Edit variants,
meta-device init + streaming (M2 — the RoPE tables must then be built lazily
on CPU; ``torch.polar`` has no meta kernel).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Primitives — formulas mirrored exactly from diffusers; T1 test is the proof
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """diffusers RMSNorm.forward: float32 variance, dtype-cast rules included."""
    input_dtype = x.dtype
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    if weight is not None:
        if weight.dtype in (torch.float16, torch.bfloat16):
            x = x.to(weight.dtype)
        x = x * weight
    else:
        x = x.to(input_dtype)
    return x


class _RMSNorm(nn.Module):
    """Parameter-compatible wrapper: state-dict key is ``<name>.weight``."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    dim: int = 256,
    max_period: int = 10000,
    scale: float = 1000.0,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
) -> torch.Tensor:
    """diffusers get_timestep_embedding with Qwen-Image's Timesteps config
    (num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000).
    """
    assert timesteps.dim() == 1, "Timesteps should be a 1d-array"
    half_dim = dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)

    emb = torch.exp(exponent).to(timesteps.dtype)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class _TimestepEmbedder(nn.Module):
    """diffusers TimestepEmbedding(256, dim, act_fn='silu') — keys linear_1/linear_2."""

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class TimeTextEmbed(nn.Module):
    """diffusers QwenTimestepProjEmbeddings (use_additional_t_cond=False).

    ``time_proj`` is parameter-free (sinusoidal), so only ``timestep_embedder.*``
    appears in state dicts — matches diffusers key-for-key.
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = _TimestepEmbedder(256, embedding_dim)

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        proj = sinusoidal_timestep_embedding(timestep, 256)
        return self.timestep_embedder(proj.to(dtype))


# ---------------------------------------------------------------------------
# RoPE (diffusers QwenEmbedRope, scale_rope=True, theta=10000)
# ---------------------------------------------------------------------------


class ImageRope(nn.Module):
    """2D-axial image RoPE + text positions continuing after the image.

    Frequency tables are plain tensors (NOT buffers/params) — diffusers' comment
    applies: registering them loses the complex imaginary part on export.
    """

    def __init__(
        self,
        theta: int = 10000,
        axes_dim: Sequence[int] = (16, 56, 56),
        scale_rope: bool = True,
        table_len: int = 4096,
    ):
        super().__init__()
        self.theta = theta
        self.axes_dim = list(axes_dim)
        self.scale_rope = scale_rope
        # explicit cpu: tables must survive meta-device construction (streaming)
        pos_index = torch.arange(table_len, device="cpu")
        neg_index = torch.arange(table_len, device="cpu").flip(0) * -1 - 1
        self.pos_freqs = torch.cat(
            [self._rope_params(pos_index, d, theta) for d in self.axes_dim], dim=1
        )
        self.neg_freqs = torch.cat(
            [self._rope_params(neg_index, d, theta) for d in self.axes_dim], dim=1
        )

    @staticmethod
    def _rope_params(index: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
        assert dim % 2 == 0
        freqs = torch.outer(
            index,
            1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float32, device="cpu").div(dim)),
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self, img_shapes: Sequence[tuple[int, int, int]], max_txt_seq_len: int, device=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (vid_freqs (S_img, sum(axes)//2), txt_freqs (S_txt, sum(axes)//2)), complex64.

        ``img_shapes`` is a list of (frame, height, width) latent-grid shapes.
        M0 supports the single-image path (diffusers warns and uses the first
        entry for variable-size batches too).
        """
        pos_freqs = self.pos_freqs.to(device) if device is not None else self.pos_freqs
        neg_freqs = self.neg_freqs.to(device) if device is not None else self.neg_freqs

        vid_freqs = []
        max_vid_index = 0
        for idx, (frame, height, width) in enumerate(img_shapes):
            vid_freqs.append(self._video_freqs(frame, height, width, idx, pos_freqs, neg_freqs))
            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)

        txt_freqs = pos_freqs[max_vid_index : max_vid_index + int(max_txt_seq_len), ...]
        return torch.cat(vid_freqs, dim=0), txt_freqs

    def _video_freqs(
        self,
        frame: int,
        height: int,
        width: int,
        idx: int,
        pos_freqs: torch.Tensor,
        neg_freqs: torch.Tensor,
    ) -> torch.Tensor:
        seq_lens = frame * height * width
        freqs_pos = pos_freqs.split([x // 2 for x in self.axes_dim], dim=1)
        freqs_neg = neg_freqs.split([x // 2 for x in self.axes_dim], dim=1)

        freqs_frame = (
            freqs_pos[0][idx : idx + frame].view(frame, 1, 1, -1).expand(frame, height, width, -1)
        )
        if self.scale_rope:
            freqs_height = torch.cat(
                [freqs_neg[1][-(height - height // 2) :], freqs_pos[1][: height // 2]], dim=0
            )
            freqs_height = freqs_height.view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = torch.cat(
                [freqs_neg[2][-(width - width // 2) :], freqs_pos[2][: width // 2]], dim=0
            )
            freqs_width = freqs_width.view(1, 1, width, -1).expand(frame, height, width, -1)
        else:
            freqs_height = freqs_pos[1][:height].view(1, height, 1, -1).expand(frame, height, width, -1)
            freqs_width = freqs_pos[2][:width].view(1, 1, width, -1).expand(frame, height, width, -1)

        freqs = torch.cat([freqs_frame, freqs_height, freqs_width], dim=-1).reshape(seq_lens, -1)
        return freqs.clone().contiguous()


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """diffusers apply_rotary_emb_qwen(use_real=False): float32 complex rotation.

    x: (B, S, H, D); freqs_cis: (S, D/2) complex64.
    """
    x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(1)  # (S, D/2) -> (S, 1, D/2)
    x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
    return x_out.type_as(x)


# ---------------------------------------------------------------------------
# Attention (diffusers QwenDoubleStreamAttnProcessor2_0 + Attention projections)
# ---------------------------------------------------------------------------


class JointAttention(nn.Module):
    """Double-stream joint attention.

    Parameter names match diffusers exactly: to_q/to_k/to_v,
    add_q_proj/add_k_proj/add_v_proj, to_out.0 (+ to_out.1 dropout slot),
    to_add_out, norm_q/norm_k/norm_added_q/norm_added_k (.weight via _RMSNorm).
    """

    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.inner_dim = inner
        self.eps = eps
        self.to_q = nn.Linear(dim, inner, bias=True)
        self.to_k = nn.Linear(dim, inner, bias=True)
        self.to_v = nn.Linear(dim, inner, bias=True)
        self.add_q_proj = nn.Linear(dim, inner, bias=True)
        self.add_k_proj = nn.Linear(dim, inner, bias=True)
        self.add_v_proj = nn.Linear(dim, inner, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=True), nn.Dropout(0.0)])
        self.to_add_out = nn.Linear(inner, dim, bias=True)
        self.norm_q = _RMSNorm(head_dim, eps)
        self.norm_k = _RMSNorm(head_dim, eps)
        self.norm_added_q = _RMSNorm(head_dim, eps)
        self.norm_added_k = _RMSNorm(head_dim, eps)

    def forward(
        self,
        img: torch.Tensor,
        txt: torch.Tensor,
        img_freqs: torch.Tensor,
        txt_freqs: torch.Tensor,
        txt_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (img_out, txt_out). txt_mask: bool (B, S_txt); image tokens always valid."""
        b, s_img, s_txt = img.shape[0], img.shape[1], txt.shape[1]
        hd = self.head_dim

        q = self.to_q(img).unflatten(-1, (-1, hd))
        k = self.to_k(img).unflatten(-1, (-1, hd))
        v = self.to_v(img).unflatten(-1, (-1, hd))
        tq = self.add_q_proj(txt).unflatten(-1, (-1, hd))
        tk = self.add_k_proj(txt).unflatten(-1, (-1, hd))
        tv = self.add_v_proj(txt).unflatten(-1, (-1, hd))

        q = self.norm_q(q)
        k = self.norm_k(k)
        tq = self.norm_added_q(tq)
        tk = self.norm_added_k(tk)

        q = apply_rope(q, img_freqs)
        k = apply_rope(k, img_freqs)
        tq = apply_rope(tq, txt_freqs)
        tk = apply_rope(tk, txt_freqs)

        # joint stream, order [text, image] — diffusers convention
        jq = torch.cat([tq, q], dim=1)
        jk = torch.cat([tk, k], dim=1)
        jv = torch.cat([tv, v], dim=1)

        if txt_mask is not None:
            image_mask = torch.ones((b, s_img), dtype=torch.bool, device=img.device)
            attn_mask = torch.cat([txt_mask, image_mask], dim=1)[:, None, None, :]
        else:
            attn_mask = None

        # model layout (B, S, H, D) -> SDPA layout (B, H, S, D), as diffusers dispatch does
        out = F.scaled_dot_product_attention(
            jq.permute(0, 2, 1, 3),
            jk.permute(0, 2, 1, 3),
            jv.permute(0, 2, 1, 3),
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        ).permute(0, 2, 1, 3)

        out = out.flatten(2, 3).to(jq.dtype)
        txt_out = self.to_add_out(out[:, :s_txt, :].contiguous())
        img_out = self.to_out[0](out[:, s_txt:, :].contiguous())
        return img_out, txt_out


# ---------------------------------------------------------------------------
# MLP (diffusers FeedForward(dim, dim_out=dim, mult=4, activation_fn="gelu-approximate"))
# ---------------------------------------------------------------------------


class _GeluProj(nn.Module):
    """diffusers GELU module: ``.proj`` Linear then F.gelu(approximate='tanh').

    Keeps the ``img_mlp.net.0.proj.*`` state-dict keys.
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    """net.0 = _GeluProj (keys net.0.proj.*), net.1 = Dropout(0), net.2 = Linear."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = dim * mult
        self.net = nn.ModuleList(
            [_GeluProj(dim, inner), nn.Dropout(0.0), nn.Linear(inner, dim, bias=True)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            x = module(x)
        return x


# ---------------------------------------------------------------------------
# Transformer block (diffusers QwenImageTransformerBlock, zero_cond_t=False path)
# ---------------------------------------------------------------------------


class QwenImageTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        # image stream
        self.img_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = JointAttention(dim, heads, head_dim, eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(dim)
        # text stream
        self.txt_mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(dim)

    @staticmethod
    def _modulate(x: torch.Tensor, mod_params: torch.Tensor):
        """AdaLN modulation: chunk(3) -> shift, scale, gate (no modulate_index path in M0)."""
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_freqs, txt_freqs = image_rotary_emb

        img_mod_params = self.img_mod(temb)
        txt_mod_params = self.txt_mod(temb)
        img_mod1, img_mod2 = img_mod_params.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod_params.chunk(2, dim=-1)

        img_normed = self.img_norm1(hidden_states)
        img_modulated, img_gate1 = self._modulate(img_normed, img_mod1)
        txt_normed = self.txt_norm1(encoder_hidden_states)
        txt_modulated, txt_gate1 = self._modulate(txt_normed, txt_mod1)

        img_attn, txt_attn = self.attn(
            img_modulated, txt_modulated, img_freqs, txt_freqs, encoder_hidden_states_mask
        )
        hidden_states = hidden_states + img_gate1 * img_attn
        encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn

        img_normed2 = self.img_norm2(hidden_states)
        img_modulated2, img_gate2 = self._modulate(img_normed2, img_mod2)
        hidden_states = hidden_states + img_gate2 * self.img_mlp(img_modulated2)

        txt_normed2 = self.txt_norm2(encoder_hidden_states)
        txt_modulated2, txt_gate2 = self._modulate(txt_normed2, txt_mod2)
        encoder_hidden_states = encoder_hidden_states + txt_gate2 * self.txt_mlp(txt_modulated2)

        # clip to prevent overflow for fp16 (diffusers behavior)
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return encoder_hidden_states, hidden_states


# ---------------------------------------------------------------------------
# Output norm (diffusers AdaLayerNormContinuous(inner, inner, affine=False, eps))
# ---------------------------------------------------------------------------


class AdaNormContinuous(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2, bias=True)
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, conditioning_embedding: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(conditioning_embedding).to(x.dtype))
        scale, shift = torch.chunk(emb, 2, dim=1)
        return self.norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class QwenImageTransformer(nn.Module):
    """Qwen-Image base text-to-image transformer (20B; 60 double-stream blocks).

    Config defaults mirror diffusers QwenImageTransformer2DModel:
    inner_dim = heads * head_dim = 24*128 = 3072, joint_attention_dim = 3584
    (Qwen2.5-VL-7B hidden size), RoPE axes (16, 56, 56), scale_rope=True.
    """

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 64,
        out_channels: int = 16,
        num_layers: int = 60,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 3584,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        inner_dim = num_attention_heads * attention_head_dim
        self.inner_dim = inner_dim

        self.pos_embed = ImageRope(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)
        self.time_text_embed = TimeTextEmbed(inner_dim)
        self.txt_norm = _RMSNorm(joint_attention_dim, eps=1e-6)
        self.img_in = nn.Linear(in_channels, inner_dim)
        self.txt_in = nn.Linear(joint_attention_dim, inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                QwenImageTransformerBlock(inner_dim, num_attention_heads, attention_head_dim)
                for _ in range(num_layers)
            ]
        )
        self.norm_out = AdaNormContinuous(inner_dim, eps=1e-6)
        self.proj_out = nn.Linear(inner_dim, patch_size * patch_size * out_channels, bias=True)

    @classmethod
    def from_config_dict(cls, config: dict) -> "QwenImageTransformer":
        """Build from a HF config.json dict (identity keymap => no remapping needed)."""
        return cls(
            patch_size=config.get("patch_size", 2),
            in_channels=config.get("in_channels", 64),
            out_channels=config.get("out_channels", 16),
            num_layers=config.get("num_layers", 60),
            attention_head_dim=config.get("attention_head_dim", 128),
            num_attention_heads=config.get("num_attention_heads", 24),
            joint_attention_dim=config.get("joint_attention_dim", 3584),
            axes_dims_rope=tuple(config.get("axes_dims_rope", (16, 56, 56))),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        img_shapes: Sequence[tuple[int, int, int]] | None = None,
    ) -> torch.Tensor:
        """hidden_states: (B, S_img, in_channels) packed latents.

        encoder_hidden_states: (B, S_txt, joint_attention_dim) text-encoder hidden states.
        encoder_hidden_states_mask: (B, S_txt) — any dtype; normalized to bool.
        timestep: (B,) — diffusion timestep (flow-match sigma * 1000 upstream).
        img_shapes: list of (frame, height, width) latent-grid shapes for RoPE.
        """
        hidden_states = self.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)

        encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        # diffusers compute_text_seq_len_from_mask: RoPE uses the full seq len;
        # the mask is normalized to bool for the joint attention mask.
        text_seq_len = encoder_hidden_states.shape[1]
        if encoder_hidden_states_mask is not None and encoder_hidden_states_mask.dtype != torch.bool:
            encoder_hidden_states_mask = encoder_hidden_states_mask.to(torch.bool)

        temb = self.time_text_embed(timestep, hidden_states.dtype)
        image_rotary_emb = self.pos_embed(
            img_shapes, max_txt_seq_len=text_seq_len, device=hidden_states.device
        )

        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                encoder_hidden_states_mask,
                temb,
                image_rotary_emb,
            )

        hidden_states = self.norm_out(hidden_states, temb)
        return self.proj_out(hidden_states)