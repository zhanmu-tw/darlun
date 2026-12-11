"""Qwen-Image-2.1 single-stream transformer — our port (DESIGN.md §4).

Ported from diffusers 0.43 ``QwenImage21Transformer2DModel``
(models/transformers/transformer_qwenimage21.py), verified bit-exact against
the oracle on tiny random weights (tests/t1_arch).

2.1 vs the original Qwen-Image transformer:
- SINGLE stream: text and image tokens share one joint sequence
- shared modulation projection feeds every block (blocks hold no mod params)
- block-causal attention: causal over the joint sequence, bidirectional
  within each image block (multi-pass SDPA path; no flex_attention needed)
- causal_condition: text/condition-image tokens modulate from t=0 (extra row)
- SwiGLU FFN (mlp_ratio 3), patch_size 1 (latents consumed unpatched)
- ZeroCenterRMSNorm (checkpoint stores scale-1) for the text projection
- QK-norm (per-head RMSNorm) in attention

Scope: prefill path only (no KV cache, no LoRA, no gradient checkpointing).
The KV cache is an optimization that changes results at ULP level in reduced
precision (diffusers documents this); it lands with the M2 scheduler work.
The oracle tests run diffusers with use_kv_cache disabled for comparison.

Parameter names match diffusers exactly (identity keymap). Streaming:
transformer_blocks are parameter-only (LayerNorms are affine-free), so
NaiveBlockStreamer can stream them; all computed tables are plain CPU tensors.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_IMG_TOKENS_PER_SLOT = 4


# ---------------------------------------------------------------------------
# shared primitives (diffusers models.normalization.RMSNorm / rope, verbatim)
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


def apply_rope(x: torch.Tensor, freqs) -> torch.Tensor:
    """Qwen rotary embedding, two numerically-equivalent forms:

    - complex (diffusers ``use_real=False``; the bit-exact default): ``freqs``
      is (S, D/2) complex64.
    - real (torch.compile-friendly): ``freqs`` is a ``(cos, sin)`` tuple — the
      same rotation in real arithmetic, because torch.compile/inductor cannot
      codegen complex operators and a complex op in every block's attention
      breaks the captured graph.

    x: (B, S, H, D). Both paths compute in float32 and cast back to x.dtype.
    """
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    if isinstance(freqs, tuple):
        cos, sin = freqs
        cos = cos.unsqueeze(1)  # (S, 1, D/2)
        sin = sin.unsqueeze(1)
        x0, x1 = xf[..., 0], xf[..., 1]
        out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(3)
        return out.type_as(x)
    freqs_cis = freqs.unsqueeze(1)  # (S, D/2) -> (S, 1, D/2)
    x_rotated = torch.view_as_complex(xf)
    x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
    return x_out.type_as(x)


def _select_modulation_rows(params: torch.Tensor, target_token_mask: torch.Tensor | None) -> torch.Tensor:
    """Broadcast per-sample modulation over the token axis (causal_condition rows).

    With causal_condition ``params`` holds B+1 rows: [0, B) from the sampled
    timestep, the trailing row from t=0. Text/condition tokens take the t=0
    row; target-image tokens take their sample's row.
    """
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)


# ---------------------------------------------------------------------------
# timestep embeddings
# ---------------------------------------------------------------------------


class TemporalTimesteps(nn.Module):
    """Sinusoidal timestep embedding; cos first half, sin second half."""

    def __init__(self, timestep_dim: int, max_period: int = 10000, time_factor: float = 1000.0):
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = time_factor
        half = timestep_dim // 2
        # explicit cpu: the buffer must survive meta-device construction
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device="cpu") / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = self.time_factor * timestep.float()
        args = timestep[:, None] * self.freqs[None].to(timestep.device)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(timestep.dtype)


class TimestepEmbedder(nn.Module):
    """diffusers TimestepEmbedding(in_channels, dim, sample_proj_bias=False): bias-free linear_1/linear_2 + SiLU."""

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=False)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim, bias=False)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        sample = self.linear_1(sample)
        sample = self.act(sample)
        return self.linear_2(sample)


class TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = TemporalTimesteps(timestep_dim=256)
        self.timestep_embedder = TimestepEmbedder(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timestep: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        timesteps_proj = self.time_proj(timestep)
        return self.timestep_embedder(timesteps_proj.to(dtype=hidden_states.dtype))


# ---------------------------------------------------------------------------
# norms / projections / FFN
# ---------------------------------------------------------------------------


class ZeroCenterRMSNorm(nn.Module):
    """RMSNorm with zero-centered weight (checkpoint stores scale-1), fp32 math."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        rrms = torch.rsqrt(torch.mean(hidden_states**2, dim=-1, keepdim=True) + self.eps)
        return (hidden_states * rrms * (self.weight.float() + 1)).to(input_dtype)


class TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.out(self.activation_fn(self.gate_layer(hidden_states)) * self.proj(hidden_states))


class AdaLayerNormContinuous(nn.Module):
    """Final adaptive norm — scale only (no shift); linear maps to embedding_dim."""

    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _select_modulation_rows(scale, target_token_mask)
        return self.norm(hidden_states) * (1 + scale)


# ---------------------------------------------------------------------------
# attention (multi-pass block-causal prefill — exact, no flex_attention)
# ---------------------------------------------------------------------------


def prefix_segments(image_ids: torch.Tensor, prefix_len: int) -> list[tuple[int, int, bool]]:
    """Split the prefix into (start, end, is_text) runs of equal image_ids."""
    prefix_ids = image_ids[:prefix_len].tolist()
    segments = []
    start = 0
    for index in range(1, prefix_len + 1):
        if index == prefix_len or prefix_ids[index] != prefix_ids[start]:
            segments.append((start, index, prefix_ids[start] < 0))
            start = index
    return segments


class QwenImage21Attention(nn.Module):
    """Single-stream attention: bias-free QKV/out, per-head QK-norm, complex RoPE."""

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.inner_dim = heads * dim_head
        self.use_bias = False

        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=False), nn.Dropout(0.0)])
        self.norm_q = _RMSNorm(dim_head, eps)
        self.norm_k = _RMSNorm(dim_head, eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        head_dim = self.inner_dim // self.heads
        query = self.to_q(hidden_states).unflatten(-1, (-1, head_dim))
        key = self.to_k(hidden_states).unflatten(-1, (-1, head_dim))
        value = self.to_v(hidden_states).unflatten(-1, (-1, head_dim))

        query = self.norm_q(query).to(value.dtype)
        key = self.norm_k(key).to(value.dtype)

        if rotary_emb is not None:
            query = apply_rope(query, rotary_emb)
            key = apply_rope(key, rotary_emb)

        seq_len_q = query.shape[1]
        if segments is None:
            # (unused in the prefill-only port; kept for interface parity)
            raise NotImplementedError("decode path (segments=None) lands with the KV cache (M2)")

        # prefill: every segment attends to keys [0, end); text segments add a
        # causal triangle over their own keys; padded text keys are dropped.
        prefix_len = segments[-1][1] if segments else 0
        outputs = []
        for start, end, is_text in segments:
            seg_mask = None
            if is_text:
                seg_len = end - start
                seg_mask = torch.cat(
                    [
                        torch.ones(seg_len, start, dtype=torch.bool, device=query.device),
                        torch.tril(torch.ones(seg_len, seg_len, dtype=torch.bool, device=query.device)),
                    ],
                    dim=1,
                )[None, None]
            if key_valid is not None:
                seg_key_valid = key_valid[:, None, None, :end]
                seg_mask = seg_key_valid if seg_mask is None else (seg_mask & seg_key_valid)
            outputs.append(
                _sdpa_model_layout(query[:, start:end], key[:, :end], value[:, :end], seg_mask)
            )
        outputs.append(
            _sdpa_model_layout(
                query[:, prefix_len:], key, value,
                None if key_valid is None else key_valid[:, None, None, :],
            )
        )
        hidden_states = torch.cat(outputs, dim=1)
        hidden_states = hidden_states[:, :seq_len_q]
        hidden_states = hidden_states.flatten(2, 3).type_as(query)

        hidden_states = self.to_out[0](hidden_states)
        return self.to_out[1](hidden_states)


def _sdpa_model_layout(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask) -> torch.Tensor:
    """F.sdpa in (B, H, S, D) layout — matches diffusers dispatch, proven bit-exact."""
    return F.scaled_dot_product_attention(
        q.permute(0, 2, 1, 3),
        k.permute(0, 2, 1, 3),
        v.permute(0, 2, 1, 3),
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    ).permute(0, 2, 1, 3)


# ---------------------------------------------------------------------------
# transformer block (single stream, shared modulation)
# ---------------------------------------------------------------------------


class QwenImage21TransformerBlock(nn.Module):
    def __init__(
        self, dim: int, num_attention_heads: int, attention_head_dim: int,
        mlp_ratio: int = 3, eps: float = 1e-6,
    ):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = QwenImage21Attention(dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = SwiGLUFeedForward(hidden_size=dim, mlp_hidden_size=dim * mlp_ratio)

    @staticmethod
    def _modulate(
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _select_modulation_rows(scale, target_token_mask)
        gate = _select_modulation_rows(gate, target_token_mask)
        return hidden_states * (1 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        target_token_mask: torch.Tensor | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)

        img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), mod1, target_token_mask)
        attn_output = self.attn(
            hidden_states=img_modulated, rotary_emb=rotary_emb, segments=segments, key_valid=key_valid
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output

        img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), mod2, target_token_mask)
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)

        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states


# ---------------------------------------------------------------------------
# RoPE over the joint sequence
# ---------------------------------------------------------------------------


class QwenImage21Rope(nn.Module):
    """3-axis rotary over the joint text/image sequence.

    Text tokens advance a shared position on all three axes. Each image block
    freezes the frame axis and lays tokens on a zero-centred h/w grid, so a
    block's spatial positions don't depend on its place in the sequence.
    Tables are plain CPU tensors (meta-construction safe), never streamed.
    """

    def __init__(self, theta: int, axes_dim: list[int], use_real: bool = False):
        super().__init__()
        self.theta = theta
        self.axes_dim = list(axes_dim)
        self.use_real = use_real
        # explicit cpu: tables must survive meta-device construction
        pos_index = torch.arange(8192, device="cpu")
        neg_index = torch.arange(1024, device="cpu").flip(0) * -1 - 1
        self.freqs = [
            torch.cat([self.rope_params(pos_index, dim, theta), self.rope_params(neg_index, dim, theta)], dim=0)
            for dim in axes_dim
        ]

    def rope_params(self, index: torch.Tensor, dim: int, theta: int = 10000) -> torch.Tensor:
        freqs = torch.outer(
            index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float32, device="cpu").div(dim))
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        # diffusers mutates self.freqs here; we keep them CPU and move per call
        # (numerically identical, no state mutation)
        freqs = [freq.to(device) for freq in self.freqs]

        frame_index, height_index, width_index = [], [], []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            image_width_index.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        frame_index = torch.tensor(frame_index, dtype=torch.long, device=device)
        height_index = frame_index.clone()
        width_index = frame_index.clone()
        height_index[image_pad_mask] = torch.tensor(image_height_index, dtype=torch.long, device=device)
        width_index[image_pad_mask] = torch.tensor(image_width_index, dtype=torch.long, device=device)

        rope = torch.cat([freqs[0][frame_index], freqs[1][height_index], freqs[2][width_index]], dim=-1)
        if self.use_real:
            # the complex freqs are polar(1, theta) = cos + i*sin, so .real/.imag
            # ARE the cos/sin tables — same values, just in a compile-friendly form
            return rope.real, rope.imag
        return rope


def build_token_metadata(
    image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(image_ids (seq,) with -1 at text, target_token_mask (seq,) bool).

    Block boundaries come from img_shapes token counts, not runs of True.
    """
    image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
    block_lengths = [math.prod(shape) for shape in img_shapes]
    if sum(block_lengths) != image_positions.numel():
        raise ValueError(
            f"img_shapes accounts for {sum(block_lengths)} image tokens but image_pad_mask marks "
            f"{image_positions.numel()}."
        )

    image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
    block_ids = torch.tensor(
        [block for block, length in enumerate(block_lengths) for _ in range(length)],
        device=image_pad_mask.device,
    )
    image_ids[image_positions] = block_ids

    target_token_mask = torch.zeros_like(image_pad_mask)
    target_token_mask[image_positions[-block_lengths[-1]:]] = True
    return image_ids, target_token_mask


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


class QwenImage21Transformer(nn.Module):
    """Qwen-Image-2.1 single-stream transformer (32L x 4096; GGUF-quantizable)."""

    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: int | None = 64,
        num_layers: int = 32,
        attention_head_dim: int = 128,
        num_attention_heads: int = 32,
        context_in_dim: int = 4096,
        mlp_ratio: int = 3,
        axes_dims_rope: tuple[int, int, int] = (16, 56, 56),
        eps: float = 1e-6,
        causal_condition: bool = True,
        rope_real: bool = False,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.causal_condition = causal_condition

        self.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(axes_dims_rope), use_real=rope_real)
        self.time_text_embed = TimestepProjEmbeddings(embedding_dim=self.inner_dim)
        self.txt_in = TextProjection(context_in_dim, self.inner_dim, eps=eps)
        self.img_in = nn.Linear(in_channels * patch_size * patch_size, self.inner_dim, bias=False)

        # one shared modulation for every block: [mod1.scale, mod1.gate, mod2.scale, mod2.gate]
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(self.inner_dim, 4 * self.inner_dim, bias=False))

        self.transformer_blocks = nn.ModuleList(
            [
                QwenImage21TransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    mlp_ratio=mlp_ratio,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(self.inner_dim, self.inner_dim, eps=eps)
        self.proj_out = nn.Linear(self.inner_dim, patch_size * patch_size * self.out_channels, bias=False)

    @classmethod
    def from_config_dict(cls, config: dict, rope_real: bool = False) -> "QwenImage21Transformer":
        """Build from the HF transformer config.json dict (identity keymap).

        ``rope_real`` is a Darlun extension (not in the checkpoint config): the
        real-arithmetic rotary form that torch.compile can trace.
        """
        return cls(
            patch_size=config.get("patch_size", 1),
            in_channels=config.get("in_channels", 64),
            out_channels=config.get("out_channels"),
            num_layers=config.get("num_layers", 32),
            attention_head_dim=config.get("attention_head_dim", 128),
            num_attention_heads=config.get("num_attention_heads", 32),
            context_in_dim=config.get("context_in_dim", 4096),
            mlp_ratio=config.get("mlp_ratio", 3),
            axes_dims_rope=tuple(config.get("axes_dims_rope", (16, 56, 56))),
            eps=config.get("eps", 1e-6),
            causal_condition=config.get("causal_condition", True),
            rope_real=rope_real,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """hidden_states: (B, cond+target tokens, in_channels*patch²) packed latents,
        condition images first, target image last.

        encoder_hidden_states: (B, S_txt, context_in_dim) text embeddings.
        timestep: (B,) — sigma in [0, 1] (pipeline divides t by 1000 upstream).
        img_shapes: per-sample [(frame, h, w), ...] latent-grid shapes.
        img_mask: (B, S_txt + target_tokens//4) — True at VLM image slots
        (each slot stands for a 2x2 group of latent tokens) and the appended
        target slots.
        """
        batch_size = hidden_states.shape[0]

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        # each VLM image slot stands for 2x2 latent tokens: expand and drop latents in
        repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

        target_tokens = math.prod(img_shapes[0][-1])
        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(batch_size, target_tokens // 4, encoder_hidden_states.shape[2]),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)
        image_ids, target_token_mask = build_token_metadata(image_pad_mask, img_shapes[0])

        timestep = timestep.to(hidden_states.dtype)
        if self.causal_condition:
            # extra t=0 row; text/condition tokens modulate from it
            timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
            modulation_mask = target_token_mask
        else:
            modulation_mask = None
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)

        # right-padded prompt positions must never be attended to
        joint_key_valid = None
        if encoder_hidden_states_mask is not None:
            joint_key_valid = torch.ones(
                batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=hidden_states.device
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

        prefix_len = int((~target_token_mask).sum())
        block_segments = prefix_segments(image_ids, prefix_len)

        joint_hidden_states = self._blocks(
            joint_hidden_states, modulation, rotary_emb, modulation_mask, block_segments, joint_key_valid
        )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        return self.proj_out(joint_hidden_states)

    def _blocks(self, joint_hidden_states, modulation, rotary_emb, modulation_mask, block_segments, joint_key_valid):
        """Dispatch the block stack through the compiled graph when present,
        falling back to eager if the lazy first-call compile fails (torch.compile
        only materializes on first call, so a break surfaces here, not at setup)."""
        compiled = getattr(self, "_compiled_blocks", None)
        if compiled is not None:
            try:
                return compiled(joint_hidden_states, modulation, rotary_emb, modulation_mask, block_segments, joint_key_valid)
            except Exception as exc:  # pragma: no cover - environment-dependent
                logger.warning("compiled transformer blocks failed (%s); using eager", exc)
                self._compiled_blocks = None
        return self._run_blocks(joint_hidden_states, modulation, rotary_emb, modulation_mask, block_segments, joint_key_valid)

    def _run_blocks(
        self,
        joint_hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb,
        modulation_mask: torch.Tensor | None,
        block_segments: list[tuple[int, int, bool]],
        joint_key_valid: torch.Tensor | None,
    ) -> torch.Tensor:
        """The 32-block transformer stack — the only compile-heavy, repeated
        code in the forward. All the graph-break-prone setup (pos_embed's and
        prefix_segments' ``.tolist()``, the ``int((~mask).sum())``) happens
        once in the caller, so this loop is pure tensor math plus one static
        Python ``segments`` list and torch.compile traces it without breaks.
        ``_compiled_blocks`` (set by the pipeline under --compile-transformer)
        swaps in the compiled version."""
        for block in self.transformer_blocks:
            joint_hidden_states = block(
                hidden_states=joint_hidden_states,
                modulation=modulation,
                rotary_emb=rotary_emb,
                target_token_mask=modulation_mask,
                segments=block_segments,
                key_valid=joint_key_valid,
            )
        return joint_hidden_states