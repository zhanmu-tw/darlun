"""Unit tests for the Qwen-Image prompt-encoding recipe (mock tokenizer/encoder).

Verifies the pipeline logic — template wrap, 34-token prefix drop, valid-token
gather, zero-padding, all-ones mask — without any model or HF tokenizer.
The 34-token alignment against the REAL tokenizer is a T2 test (needs the
downloaded Qwen tokenizer.json).
"""

from __future__ import annotations

import torch

from darlun.engine.models.text_encoder.prompting import (
    PROMPT_TEMPLATE_ENCODE,
    TEMPLATE_START_IDX,
    encode_prompt,
)


class MockBatch:
    def __init__(self, ids: torch.Tensor, mask: torch.Tensor):
        self.input_ids = ids
        self.attention_mask = mask

    def to(self, device):  # noqa: D102 - tensors already on cpu
        return self


class MockTokenizer:
    """Character-level deterministic 'tokenizer': id = (ord(c) * 7) % 89 + 1."""

    def __call__(self, texts, max_length, padding, truncation, return_tensors):
        rows = [[(ord(c) * 7) % 89 + 1 for c in t] for t in texts]
        if truncation:
            rows = [r[:max_length] for r in rows]
        if padding:
            width = max(len(r) for r in rows)
            rows = [r + [0] * (width - len(r)) for r in rows]
        else:
            width = max(len(r) for r in rows)
        ids = torch.tensor(rows, dtype=torch.long)
        mask = (ids != 0).long()
        return MockBatch(ids, mask)


def _deterministic_encoder(hidden_dim: int = 8):
    """Encoder stub: hidden[b, s, :] = b*1000 + s (identifiable per position)."""

    def enc(ids, am):
        b, s = ids.shape
        pos = torch.arange(s, dtype=torch.float32)[None, :, None]
        batch = torch.arange(b, dtype=torch.float32)[:, None, None] * 1000
        return (batch + pos).expand(b, s, hidden_dim)

    return enc


def test_template_matches_diffusers():
    expected = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
        "texture, quantity, text, spatial relationships of the objects and background:"
        "<|im_end|>\n<|im_start|>user\na fox<|im_end|>\n<|im_start|>assistant\n"
    )
    assert PROMPT_TEMPLATE_ENCODE.format("a fox") == expected
    assert TEMPLATE_START_IDX == 34


def test_encode_prompt_drops_prefix_and_pads():
    prompts = ["short", "a considerably longer prompt than the other one"]
    embeds, mask = encode_prompt(MockTokenizer(), _deterministic_encoder(), prompts)

    b, seq_len, hidden = embeds.shape
    assert hidden == 8
    assert seq_len > TEMPLATE_START_IDX  # template prefix is longer than 34 chars*7... (sanity)

    # every sequence is longer than the prefix after mock tokenization
    tok = MockTokenizer()
    batch = tok([PROMPT_TEMPLATE_ENCODE.format(p) for p in prompts],
                max_length=1024 + TEMPLATE_START_IDX, padding=True, truncation=True,
                return_tensors="pt")
    lengths = batch.attention_mask.sum(dim=1)
    for i in range(b):
        kept = int(lengths[i]) - TEMPLATE_START_IDX
        # kept tokens are the encoder's positions 34..lengths[i], in order
        expected_rows = (i * 1000 + torch.arange(TEMPLATE_START_IDX, int(lengths[i]), dtype=torch.float32))
        assert torch.equal(embeds[i, :kept], expected_rows[:, None].expand(kept, 8))
        # padding tail is zeros
        assert torch.equal(embeds[i, kept:], torch.zeros(seq_len - kept, 8))
        # mask marks kept tokens (1) vs zero-padding (0) — not all ones!
        assert mask[i].tolist() == [1] * kept + [0] * (seq_len - kept)


def test_encode_prompt_truncation_caps_length():
    # a prompt far longer than max_length gets truncated by the mock tokenizer
    long_prompt = "x" * 5000
    embeds, mask = encode_prompt(MockTokenizer(), _deterministic_encoder(), long_prompt)
    # mock truncates at max_length=1058 -> kept = 1058 - 34
    assert embeds.shape[1] == 1058 - TEMPLATE_START_IDX
    assert mask.sum().item() == embeds.shape[1]