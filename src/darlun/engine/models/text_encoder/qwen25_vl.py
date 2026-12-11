"""Qwen2.5-VL text encoder — the LLM decoder part only (DESIGN.md §4.2).

Ground truth: transformers 5.27 ``Qwen2_5_VLTextModel``
(transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py).

Established by experiment (see DESIGN.md §4.5 oracle strategy): the Qwen-Image
pipeline's ``hidden_states[-1]`` from ``Qwen2_5_VLForConditionalGeneration``
with ``output_hidden_states=True`` is **bit-identical** to
``Qwen2_5_VLTextModel.last_hidden_state`` — the post-final-norm output. The
vision tower never runs for text-only input, so it is not implemented at all.

Parameter names are transformers-compatible: identity keymap against
``Qwen2_5_VLTextModel`` state dicts (the original HF checkpoint's ``model.``
prefix and ``visual.*`` / ``lm_head`` keys are handled by the loader keymap,
M2/T2).

The text-only forward mirrors the oracle exactly:
- M-RoPE frequency recomposition per ``mrope_section`` with ``cat(freq, freq)``
  to head_dim — for text-only input all three position axes are identical, so
  this equals standard RoPE, but the source path is mirrored for fidelity
- transformers RMSNorm semantics (fp32 normalize → cast to input dtype →
  weight multiply) — note: NOT diffusers' RMSNorm, which differs
- GQA: native ``enable_gqa`` when the mask is None, explicit ``repeat_kv``
  otherwise — matching transformers' ``sdpa_attention_forward`` branch order
- bool 4D causal+padding mask, or None (→ ``is_causal=True``) when unpadded
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Primitives — transformers 5.27 semantics, mirrored exactly
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """transformers Qwen2_5_VLRMSNorm: fp32 variance, cast back, then weight."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """transformers rotate_half: GPT-NeoX-style half rotation."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """transformers repeat_kv: (B, Hkv, S, D) -> (B, Hkv*n_rep, S, D) via expand+reshape."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def pack_gqa(hidden_states: torch.Tensor | None, n_rep: int) -> torch.Tensor | None:
    """transformers pack_gqa for single-query-token decode: (B, Hq, 1, D) -> (B, Hkv, n_rep, D)."""
    if hidden_states is None or hidden_states.shape[1] == 1:
        return hidden_states
    batch, num_attention_heads, _, dim = hidden_states.shape
    return hidden_states.reshape(batch, num_attention_heads // n_rep, n_rep, dim)


class RotaryEmbedding(nn.Module):
    """transformers Qwen2_5_VLRotaryEmbedding (rope_type='default', attention_scaling=1.0).

    ``inv_freq`` is a non-persistent buffer (computed from config, never in
    state dicts) — same as the oracle.
    """

    def __init__(self, head_dim: int, rope_theta: float, mrope_section: Sequence[int] = (16, 24, 24)):
        super().__init__()
        # explicit cpu: the inv_freq buffer must survive meta-device construction
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float, device="cpu") / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = list(mrope_section)

    @staticmethod
    def _recompose(freq: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        """M-RoPE recomposition: chunk i of the freq grid comes from axis (i % 3),
        then cat(freq, freq) expands to full head_dim."""
        freq = torch.cat(
            [m[i % 3] for i, m in enumerate(freq.split(mrope_section, dim=-1))], dim=-1
        )
        return torch.cat((freq, freq), dim=-1)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """position_ids: (3, B, S) — for text-only all three axes are identical.

        Returns (cos, sin) each (B, S, head_dim), cast to x.dtype.
        """
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos()
        sin = freqs.sin()
        cos = self._recompose(cos, self.mrope_section)
        sin = self._recompose(sin, self.mrope_section)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Attention (Qwen2_5_VLAttention + transformers sdpa_attention_forward path)
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.is_causal = True
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        # apply_rotary_pos_emb (unsqueeze_dim=1 for (B, H, S, D))
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        query_states = (query_states * cos_u) + (rotate_half(query_states) * sin_u)
        key_states = (key_states * cos_u) + (rotate_half(key_states) * sin_u)

        # GQA + SDPA — branch order mirrors transformers sdpa_attention_forward:
        #   native enable_gqa iff no mask and head_dim <= 256 (CPU/CUDA path of
        #   use_gqa_in_sdpa), else pack_gqa for q_len==1, else repeat_kv.
        sdpa_kwargs: dict = {}
        if self.num_key_value_groups > 1:
            use_gqa = (
                attention_mask is None and key_states.shape[-1] == value_states.shape[-1] <= 256
            )
            if use_gqa:
                sdpa_kwargs["enable_gqa"] = True
            elif q_len == 1:
                query_states = pack_gqa(query_states, self.num_key_value_groups)
                attention_mask = pack_gqa(attention_mask, self.num_key_value_groups)
            else:
                key_states = repeat_kv(key_states, self.num_key_value_groups)
                value_states = repeat_kv(value_states, self.num_key_value_groups)

        is_causal = q_len > 1 and attention_mask is None and self.is_causal

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=self.scaling,
            is_causal=is_causal,
            **sdpa_kwargs,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(attn_output)


class MLP(nn.Module):
    """transformers Qwen2MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), bias=False."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()  # ACT2FN["silu"] == F.silu (verified identical)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """transformers Qwen2_5_VLDecoderLayer: pre-norm residual blocks."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden_size, num_heads, num_kv_heads, head_dim)
        self.mlp = MLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask, cos, sin)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# ---------------------------------------------------------------------------
# Text encoder
# ---------------------------------------------------------------------------


class Qwen2_5VLTextEncoder(nn.Module):
    """Qwen2.5 LLM decoder (the text half of Qwen2.5-VL) for prompt encoding.

    Config defaults mirror Qwen2.5-VL-7B-Instruct's text_config:
    hidden 3584, 28 heads, 4 KV heads, head_dim 128, 28 layers, rope_theta 1e6,
    mrope_section [16, 24, 24].
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1000000.0,
        mrope_section: Sequence[int] = (16, 24, 24),
        pad_token_id: int | None = 0,
        max_position_embeddings: int | None = None,
    ):
        super().__init__()
        # carried for config fidelity (inv_freq doesn't depend on it in the
        # default rope path; future long-context work may)
        self.max_position_embeddings = max_position_embeddings
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size, pad_token_id)
        self.layers = nn.ModuleList(
            [
                DecoderLayer(
                    hidden_size, intermediate_size, num_attention_heads,
                    num_key_value_heads, self.head_dim, rms_norm_eps,
                )
                for _ in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(self.head_dim, rope_theta, mrope_section)

    @classmethod
    def from_config_dict(cls, config: dict) -> "Qwen2_5VLTextEncoder":
        """Build from the ``text_config`` section of a Qwen2.5-VL config.json.

        Handles both legacy (``rope_theta`` top-level, ``rope_scaling``) and
        transformers-5 (``rope_parameters``) layouts.
        """
        rope_scaling = config.get("rope_scaling") or {}
        rope_parameters = config.get("rope_parameters") or {}
        rope_theta = (
            config.get("rope_theta")
            or rope_scaling.get("rope_theta")
            or rope_parameters.get("rope_theta")
            or 1000000.0
        )
        mrope_section = (
            rope_scaling.get("mrope_section")
            or rope_parameters.get("mrope_section")
            or (16, 24, 24)
        )
        hidden_size = config["hidden_size"]
        num_heads = config["num_attention_heads"]
        return cls(
            vocab_size=config["vocab_size"],
            hidden_size=hidden_size,
            intermediate_size=config["intermediate_size"],
            num_hidden_layers=config["num_hidden_layers"],
            num_attention_heads=num_heads,
            num_key_value_heads=config["num_key_value_heads"],
            head_dim=config.get("head_dim", hidden_size // num_heads),
            rms_norm_eps=config.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            mrope_section=tuple(mrope_section),
            pad_token_id=config.get("pad_token_id", 0),
            max_position_embeddings=config.get("max_position_embeddings"),
        )

    def _build_mask(
        self, attention_mask: torch.Tensor | None, bsz: int, seq_len: int, device
    ) -> torch.Tensor | None:
        """Mirrors transformers create_causal_mask/sdpa_mask for prefill (no cache).

        Unpadded (or None) mask -> None (SDPA ``is_causal`` path).
        Padded -> bool (B, 1, S, S): attend iff kv <= q AND key not padded.
        """
        if attention_mask is None:
            return None
        padding_mask = attention_mask
        if bool(padding_mask.all()):
            return None
        idx = torch.arange(seq_len, device=device)
        causal = idx[None, :] <= idx[:, None]  # (S, S)
        valid = padding_mask.to(torch.bool)[:, None, :]  # (B, 1, S)
        return (causal[None, :, :] & valid)[:, None, :, :]  # (B, 1, S, S)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns post-final-norm hidden states (B, S, hidden) — the pipeline's
        ``hidden_states[-1]``. Text-only: no vision tower, no cache, no generation.
        """
        hidden_states = self.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape

        # text-only position ids: arange(S) broadcast to the 3 M-RoPE axes
        position_ids = torch.arange(seq_len, device=hidden_states.device).view(1, 1, -1).expand(3, bsz, -1)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        attn_mask = self._build_mask(attention_mask, bsz, seq_len, hidden_states.device)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attn_mask, cos, sin)

        return self.norm(hidden_states)