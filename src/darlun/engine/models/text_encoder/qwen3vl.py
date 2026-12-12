"""Qwen3-VL text encoder — the LLM decoder part only (DESIGN.md §4.2).

Ground truth: transformers 5.27 ``Qwen3VLTextModel``
(transformers/models/qwen3_vl/modeling_qwen3_vl.py), the text half of
Qwen-Image-2.1's prompt encoder (text_config: hidden 4096, 36 layers, 32 q
heads / 8 kv heads, head_dim 128, rope_theta 5e6, mrope_section [24, 20, 20]).

As with Qwen2.5-VL, the vision tower never runs for text-only input, so it is
not implemented at all. Parameter names are transformers-compatible: identity
keymap against ``Qwen3VLTextModel`` state dicts (the full-checkpoint prefix
``model.language_model.`` is handled by the loader keymap).

Qwen3 deltas vs the Qwen2.5 port (qwen25_vl.py), each verified against the
5.27 source:

- **QK-norm**: per-head RMSNorm (``q_norm`` / ``k_norm``, sized head_dim) is
  applied to q/k right after projection — on the (B, S, H, D) view, before
  transpose and before RoPE. Qwen2.5 has no such norms.
- **Attention bias**: ``attention_bias`` config flag (default False, and False
  in the real 2.1 text_config); Qwen2.5-VL always had bias.
- **M-RoPE recomposition**: Qwen3VL interleaves the axes differently from
  Qwen2.5 — within the first ``mrope_section[1]*3`` frequency slots, slots
  ≡1 (mod 3) come from the H axis and ≡2 (mod 3) from W; everything else
  (including all slots past that) comes from T. Default section [24, 20, 20].
  For text-only prefill all three axes are identical, so the recomposition is
  numerically a no-op vs standard RoPE, but the source path is mirrored.
- ``attention_scaling`` is 1.0 for rope_type='default' (the only type in the
  2.1 config), so the oracle's ``cos * attention_scaling`` is omitted, and
  ``original_inv_freq`` (dynamic-scaling scratch, non-persistent) is not kept.
- transformers RMSNorm semantics (fp32 normalize → cast to input dtype →
  weight multiply) — same as Qwen2.5, NOT diffusers' RMSNorm.
- GQA: native ``enable_gqa`` when the mask is None, explicit ``repeat_kv``
  otherwise — matching transformers' ``sdpa_attention_forward`` branch order.
- bool 4D causal+padding mask, or None (→ ``is_causal=True``) when unpadded.

Output convention — PRE-final-norm: diffusers' ``pipeline_qwenimage21.py``
registers a forward hook on the text model's final norm that returns the
module's INPUT, so the Qwen-Image-2.1 transformer was trained on the last
decoder layer's output *before* the final RMSNorm. ``forward`` therefore
returns the pre-norm output by default (matching what the pipeline consumes);
``forward(..., final_norm=True)`` returns ``self.norm(hidden)`` — the plain
transformers ``last_hidden_state`` — for callers that want it. The norm
module is kept: it exists in the checkpoint and must load.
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
    """transformers Qwen3VLTextRMSNorm: fp32 variance, cast back, then weight."""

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
    """transformers Qwen3VLTextRotaryEmbedding (rope_type='default').

    ``inv_freq`` is a non-persistent buffer (computed from config, never in
    state dicts) — same as the oracle. The oracle's ``original_inv_freq``
    clone only feeds dynamic rope rescaling (unused at rope_type='default')
    and is not kept.
    """

    def __init__(self, head_dim: int, rope_theta: float, mrope_section: Sequence[int] = (24, 20, 20)):
        super().__init__()
        # explicit cpu + plain attribute (NOT a buffer): the inv_freq must survive
        # meta-device construction AND stay fp32. A registered buffer would be
        # cast to bf16 by ``.to(bf16)`` (as the rest of the model), rounding the
        # RoPE frequencies — the transformers reference keeps inv_freq in fp32
        # (``dtype=torch.float``) and only the forward's multiply casts inputs.
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float, device="cpu") / head_dim)
        )
        self.inv_freq = inv_freq
        self.mrope_section = list(mrope_section)

    @staticmethod
    def _recompose(freq: torch.Tensor, mrope_section: list[int]) -> torch.Tensor:
        """Qwen3VL ``recomposition_frequencies``: freq is (3, B, S, head_dim//2) —
        axis 0 (T) is the base; within the first ``mrope_section[1]*3`` slots,
        slots ≡1 (mod 3) are overwritten from H and ≡2 (mod 3) from W; all
        remaining slots stay T. Then cat(freq, freq) expands to full head_dim.
        (In-place on ``freq``, exactly as the oracle does.)"""
        freqs_thw = freq[0]
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """position_ids: (3, B, S) — for text-only all three axes are identical.

        Returns (cos, sin) each (B, S, head_dim), cast to x.dtype.
        """
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos()
        sin = freqs.sin()
        # oracle multiplies by attention_scaling (=1.0 at rope_type='default')
        cos = self._recompose(cos, self.mrope_section)
        sin = self._recompose(sin, self.mrope_section)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Attention (Qwen3VLTextAttention + transformers sdpa_attention_forward path)
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 bias: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.is_causal = True
        self.scaling = head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=bias)
        # QK-norm: per-head RMSNorm on head_dim only (Qwen3, unlike Qwen2.5)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()
        hidden_shape = (bsz, q_len, -1, self.head_dim)

        # oracle applies q_norm/k_norm on the (B, S, H, D) view, then transposes
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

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
    """transformers Qwen3VLTextMLP: down_proj(silu(gate_proj(x)) * up_proj(x)), bias=False."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()  # ACT2FN["silu"] == F.silu (verified identical)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """transformers Qwen3VLTextDecoderLayer: pre-norm residual blocks."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, eps: float, bias: bool = False):
        super().__init__()
        self.self_attn = Attention(hidden_size, num_heads, num_kv_heads, head_dim, bias=bias)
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


class Qwen3VLTextEncoder(nn.Module):
    """Qwen3-VL LLM decoder (the text half of Qwen-Image-2.1's prompt encoder).

    Config defaults mirror the Qwen-Image-2.1 text_config: hidden 4096, 36
    layers, 32 heads, 8 KV heads, head_dim 128, rope_theta 5e6, mrope_section
    [24, 20, 20], no attention bias.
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
        rope_theta: float = 500000.0,
        mrope_section: Sequence[int] = (24, 20, 20),
        attention_bias: bool = False,
        pad_token_id: int | None = None,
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
                    bias=attention_bias,
                )
                for _ in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(self.head_dim, rope_theta, mrope_section)

    @classmethod
    def from_config_dict(cls, config: dict) -> "Qwen3VLTextEncoder":
        """Build from the ``text_config`` section of a Qwen-Image-2.1 config.json.

        Handles both legacy (``rope_theta`` top-level, ``rope_scaling``) and
        transformers-5 (``rope_parameters``) layouts, mirroring qwen25_vl.py.
        """
        rope_scaling = config.get("rope_scaling") or {}
        rope_parameters = config.get("rope_parameters") or {}
        rope_theta = (
            config.get("rope_theta")
            or rope_scaling.get("rope_theta")
            or rope_parameters.get("rope_theta")
            or 500000.0
        )
        mrope_section = (
            rope_scaling.get("mrope_section")
            or rope_parameters.get("mrope_section")
            or (24, 20, 20)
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
            attention_bias=config.get("attention_bias", False),
            pad_token_id=config.get("pad_token_id", None),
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
        final_norm: bool = False,
        position_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Returns hidden states (B, S, hidden), or a tuple of per-layer states.

        ``final_norm=False`` (default): the last decoder layer's output BEFORE
        the final RMSNorm — what diffusers' Qwen-Image-2.1 pipeline consumes
        (it hooks the oracle's final norm to return its input, and the
        transformer was trained on that pre-norm output).
        ``final_norm=True``: post-final-norm output — the plain transformers
        ``last_hidden_state`` convention (same as qwen25_vl.py's forward).

        ``position_ids``: optional explicit (B, S) text position ids, broadcast
        to the 3 M-RoPE axes. FLUX.3 passes padding positions as 1 (the training
        environment's convention); Qwen-Image-2.1 omits it (plain arange).

        ``output_hidden_states=True``: return the transformers ``hidden_states``
        tuple — index 0 is the embedding output, index ``i`` the output of
        decoder layer ``i-1`` (post-layer, PRE-final-norm). FLUX.3's text
        encoder stacks ``hidden_states[4, 8, ..., 32]`` (see qwen3vl_flux3.py).

        Text-only: no vision tower, no cache, no generation.
        """
        hidden_states = self.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape

        if position_ids is None:
            # text-only position ids: arange(S) broadcast to the 3 M-RoPE axes
            # (the oracle expands to 4 axes then drops axis 0 — identical result)
            position_ids = torch.arange(seq_len, device=hidden_states.device).view(1, 1, -1).expand(3, bsz, -1)
        elif position_ids.ndim == 2:
            # explicit (B, S) text ids (FLUX.3): broadcast to the 3 M-RoPE axes
            position_ids = position_ids.view(1, bsz, -1).expand(3, bsz, -1)
        cos, sin = self.rotary_emb(hidden_states, position_ids)

        attn_mask = self._build_mask(attention_mask, bsz, seq_len, hidden_states.device)

        if output_hidden_states:
            all_hidden_states = [hidden_states]  # index 0 = embeddings (transformers convention)
            for decoder_layer in self.layers:
                hidden_states = decoder_layer(hidden_states, attn_mask, cos, sin)
                all_hidden_states.append(hidden_states)
            return tuple(all_hidden_states)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states, attn_mask, cos, sin)

        return self.norm(hidden_states) if final_norm else hidden_states
