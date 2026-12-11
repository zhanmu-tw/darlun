"""Qwen-Image prompt-encoding recipe (DESIGN.md §4.2).

Mirrors diffusers ``QwenImagePipeline._get_qwen_prompt_embeds`` exactly
(pipeline_qwenimage.py, diffusers 0.43):

1. wrap each prompt in the hardcoded system/user template
2. tokenize with max_length = 1024 + 34, padding + truncation
3. run the text encoder (post-final-norm hidden states)
4. gather valid tokens per sequence, drop the first 34 (template prefix)
5. zero-pad to the batch max; attention mask = 1 for kept tokens, 0 for padding
   (the transformer's joint attention must not attend to padded text tokens)

The 34-token prefix alignment is tokenizer-specific — the T2 test verifies it
against the real Qwen tokenizer (downloaded), T1/unit tests use mocks.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

# Verbatim from diffusers QwenImagePipeline.__init__
PROMPT_TEMPLATE_ENCODE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
TEMPLATE_START_IDX = 34
TOKENIZER_MAX_LENGTH = 1024


def encode_prompt(
    tokenizer: Callable,
    encoder: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    prompts: str | Sequence[str],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    max_sequence_length: int = TOKENIZER_MAX_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (prompt_embeds (B, L, H), encoder_attention_mask (B, L)).

    ``tokenizer`` must accept (list[str], max_length, padding, truncation,
    return_tensors="pt") and return an object with ``input_ids`` /
    ``attention_mask`` (HF batch encodings do). ``encoder`` maps
    (input_ids, attention_mask) -> post-norm hidden states.
    """
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    device = torch.device(device)

    txt = [PROMPT_TEMPLATE_ENCODE.format(p) for p in prompts]
    tokens = tokenizer(
        txt,
        max_length=TOKENIZER_MAX_LENGTH + TEMPLATE_START_IDX,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    hidden = encoder(tokens.input_ids, tokens.attention_mask)

    # per-sequence valid-token gather (diffusers _extract_masked_hidden)
    bool_mask = tokens.attention_mask.bool()
    valid_lengths = bool_mask.sum(dim=1)
    selected = hidden[bool_mask]
    split = torch.split(selected, valid_lengths.tolist(), dim=0)
    # drop the template prefix
    split = [e[TEMPLATE_START_IDX:] for e in split]

    attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split]
    max_len = max(e.size(0) for e in split)
    prompt_embeds = torch.stack(
        [torch.cat([u, u.new_zeros(max_len - u.size(0), u.size(1))]) for u in split]
    )
    encoder_attention_mask = torch.stack(
        [torch.cat([u, u.new_zeros(max_len - u.size(0))]) for u in attn_mask_list]
    )

    return prompt_embeds.to(dtype=dtype, device=device), encoder_attention_mask