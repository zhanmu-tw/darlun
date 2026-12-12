"""FLUX.3 text encoder — Qwen3-VL-4B multi-depth feature extraction (KLEIN-PLAN.md §3.3).

Ground truth: diffusers ``main`` ``Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds``
(modular_pipelines/flux3/encoders.py). The FLUX.3 transformer is conditioned on a
**stack of 8 intermediate Qwen3-VL hidden states**, not the pre-final-norm single
state used by Qwen-Image-2.1.

Reuses the Qwen3-VL text tower port in ``qwen3vl.py`` (which is fully
config-parameterized — the 4B config is ``hidden_size=2560``, 36 layers, vs the
8B's 4096). The FLUX.3-specific recipe:

- Prompt goes through the Qwen3-VL chat template with ``add_generation_prompt``.
- The text window is the prompt length rounded up to a multiple of 80 tokens
  (capped at ``max_sequence_length``), right-padded — the padding is masked
  inside Qwen3-VL but *not* in the transformer, so the window size is part of
  the model recipe.
- Padding positions get position id 1 (the training environment's convention;
  transformers 5.x would otherwise use 0), passed explicitly.
- Hidden states of layers ``(4, 8, 12, 16, 20, 24, 28, 32)`` are stacked along
  the channel dim → ``8 x 2560 = 20480`` per token, projected to 3072 by the
  transformer's ``context_embedder``.

.. note:: the exact ``hidden_states[k]`` indexing (index 0 = embeddings, index
   ``k`` = output of decoder layer ``k-1``) matches the transformers convention
   and is the M0-verify item — the FLUX.3 checkpoint was trained against
   transformers 4.57, and the installed 5.27 does not expose
   ``output_hidden_states`` on ``Qwen3VLForConditionalGeneration`` at all (the
   oracle is diffusers ``main`` + its pinned transformers).
"""

from __future__ import annotations

import math

import torch

from darlun.engine.models.text_encoder.qwen3vl import Qwen3VLTextEncoder
from darlun.engine.prompt_cache import PromptEmbedCache

# Indices of the text-encoder hidden layers whose states are stacked
# (diffusers Flux3TextEncoderStep default).
FLUX3_TEXT_ENCODER_OUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
FLUX3_PAD_MULTIPLE = 80
FLUX3_MAX_SEQUENCE_LENGTH = 8192


class Flux3TextEncoder:
    """Wraps the Qwen3-VL text tower with the FLUX.3 multi-depth output recipe.

    ``model`` is a :class:`~darlun.engine.models.text_encoder.qwen3vl.Qwen3VLTextEncoder`
    built from the Qwen3-VL-4B ``text_config`` (hidden 2560, 36 layers). The
    processor is the Qwen3-VL ``AutoProcessor`` (for the chat template + fast
    tokenizer). ``joint_attention_dim`` is ``hidden_size * len(out_layers)``.
    """

    def __init__(
        self,
        model: Qwen3VLTextEncoder,
        processor,
        *,
        out_layers: tuple[int, ...] = FLUX3_TEXT_ENCODER_OUT_LAYERS,
        pad_multiple: int = FLUX3_PAD_MULTIPLE,
        max_sequence_length: int = FLUX3_MAX_SEQUENCE_LENGTH,
    ):
        self.model = model
        self.processor = processor
        self.out_layers = tuple(out_layers)
        self.pad_multiple = pad_multiple
        self.max_sequence_length = max_sequence_length
        # repeat prompts skip the (streamed) encode entirely — deterministic
        self._prompt_cache = PromptEmbedCache()

    @property
    def hidden_size(self) -> int:
        return self.model.embed_tokens.weight.shape[1]

    @property
    def joint_attention_dim(self) -> int:
        return self.hidden_size * len(self.out_layers)

    def _encode(self, prompt: str) -> torch.Tensor:
        """Returns prompt_embeds (1, S, num_channels * hidden_dim)."""
        tokenizer = self.processor
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        # window = prompt length rounded up to the pad multiple, capped
        real_length = tokenizer.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_sequence_length)[
            "input_ids"
        ].shape[1]
        padded_length = min(math.ceil(real_length / self.pad_multiple) * self.pad_multiple, self.max_sequence_length)
        inputs = tokenizer.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=padded_length,
        )

        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        # padding positions get position id 1 (training-environment convention)
        position_ids = torch.arange(padded_length, device=device)[None].masked_fill(attention_mask == 0, 1)

        hidden_states = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
        )
        # stack the selected layer outputs along the channel dim: (1, 8, S, H)
        out = torch.stack([hidden_states[k] for k in self.out_layers], dim=1)
        out = out.to(dtype=dtype, device=device)
        batch_size, num_channels, seq_len, hidden_dim = out.shape
        return out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """Returns prompt_embeds (1, S, joint_attention_dim).

        A repeat prompt is served from the cache (bit-identical; the caller's
        ``.to(device, dtype)`` moves the CPU tensor back)."""
        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            return cached
        embeds = self._encode(prompt)
        self._prompt_cache.put(prompt, embeds.detach().cpu())
        return embeds
