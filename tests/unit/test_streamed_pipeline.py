"""M1 acceptance: full pipeline from a diffusers-format directory, streamed.

Builds a tiny fake "model directory" (transformer + text-encoder + vae layouts
with random weights — same tiny configs as the T1 oracle tests), loads it
through ``DarlunQwenImagePipeline.from_pretrained`` twice — fully resident
(``stream=False``) and block-streamed (``stream=True``) — and asserts the
generated images are BIT-EXACT. This is the M1 acceptance criterion minus the
real weights (T3 on owl).

The tokenizer is the T1-style mock (deterministic, dependency-free).
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from darlun.harness.compare import assert_bit_exact  # noqa: E402
from darlun.engine.qwen_image_pipeline import DarlunQwenImagePipeline  # noqa: E402

# Same tiny configs as tests/t1_arch/test_qwen_image_pipeline.py so the pieces
# fit together: te hidden 512 == tf joint_attention_dim; vae z_dim 4 * 4 == tf
# in_channels 16; 32x32 image -> latent grid -> packed tokens.
TEXT_CFG = dict(
    vocab_size=97, hidden_size=512, intermediate_size=1024, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6,
    rope_theta=1000000.0, max_position_embeddings=256, pad_token_id=0,
)
TRANSFORMER_CFG = dict(
    patch_size=2, in_channels=16, out_channels=4, num_layers=2,
    attention_head_dim=10, num_attention_heads=2, joint_attention_dim=512,
    axes_dims_rope=(2, 4, 4),
)
VAE_CFG = dict(
    base_dim=16, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, attn_scales=[],
    temperal_downsample=[False], dropout=0.0, input_channels=3,
    latents_mean=[0.1] * 4, latents_std=[1.3] * 4,
)
GEN = dict(height=32, width=32, num_inference_steps=4, true_cfg_scale=1.0, seed=123)


class MockBatch:
    def __init__(self, ids, mask):
        self.input_ids = ids
        self.attention_mask = mask

    def to(self, device):
        return self


class MockTokenizer:
    """Character-level deterministic tokenizer, shared by both pipelines."""

    def __call__(self, texts, max_length, padding, truncation, return_tensors):
        rows = [[(ord(c) * 7) % 89 + 1 for c in t] for t in texts]
        if truncation:
            rows = [r[:max_length] for r in rows]
        width = max(len(r) for r in rows)
        rows = [r + [0] * (width - len(r)) for r in rows]
        ids = torch.tensor(rows, dtype=torch.long)
        return MockBatch(ids, (ids != 0).long())


def _build_fake_model_dir(tmp_path):
    """diffusers/transformers layout dirs with random weights (identity keymaps
    for transformer/vae, ``model.language_model.`` prefix + visual/lm_head for
    the text encoder — the layouts the loader must handle)."""
    from darlun.engine.models.qwen_image.transformer import QwenImageTransformer
    from darlun.engine.models.text_encoder.qwen25_vl import Qwen2_5VLTextEncoder
    from darlun.engine.models.vae.qwen_image_vae import QwenImageVAE

    g = torch.Generator().manual_seed(42)

    # transformer: single-file diffusers layout
    tf_dir = tmp_path / "transformer"
    tf_dir.mkdir()
    tf = QwenImageTransformer(**TRANSFORMER_CFG).eval()
    save_file({k: v.detach().clone() for k, v in tf.state_dict().items()},
              tf_dir / "diffusion_pytorch_model.safetensors")
    (tf_dir / "config.json").write_text(json.dumps(TRANSFORMER_CFG))

    # text encoder: transformers Qwen2.5-VL layout
    te_dir = tmp_path / "text_encoder"
    te_dir.mkdir()
    te = Qwen2_5VLTextEncoder(**TEXT_CFG).eval()
    sd = {"model.language_model." + k: v.detach().clone() for k, v in te.state_dict().items()}
    sd["model.visual.blocks.0.weight"] = torch.randn(2, 2, generator=g)  # skipped on load
    sd["lm_head.weight"] = torch.randn(TEXT_CFG["vocab_size"], TEXT_CFG["hidden_size"], generator=g)
    save_file(sd, te_dir / "model.safetensors")
    (te_dir / "config.json").write_text(json.dumps({"text_config": TEXT_CFG}))

    # vae: single-file diffusers layout
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    vae = QwenImageVAE(**VAE_CFG).eval()
    save_file({k: v.detach().clone() for k, v in vae.state_dict().items()},
              vae_dir / "diffusion_pytorch_model.safetensors")
    (vae_dir / "config.json").write_text(json.dumps(VAE_CFG))

    return tmp_path


def test_streamed_pipeline_bit_exact_vs_resident(tmp_path):
    model_dir = _build_fake_model_dir(tmp_path)
    tok = MockTokenizer()

    ref = DarlunQwenImagePipeline.from_pretrained(str(model_dir), stream=False, tokenizer=tok)
    streamed = DarlunQwenImagePipeline.from_pretrained(
        str(model_dir), stream=True, tokenizer=tok, ram_budget_gb=0.0,
    )

    # force deterministic SDPA dispatch, as the T1 oracle tests do
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.MATH]), torch.no_grad():
        ref_image = ref.generate("a tiny cat", **GEN)
        stream_image = streamed.generate("a tiny cat", **GEN)

    assert_bit_exact(
        {"image": ref_image}, {"image": stream_image}, context="M1 streamed pipeline bit-exact"
    )
    # sanity: blocks really streamed (back on meta after the run)
    assert all(p.is_meta for p in streamed.transformer.transformer_blocks.parameters())
    assert all(p.is_meta for p in streamed.text_encoder.layers.parameters())
    # and the output is a sane image tensor
    assert stream_image.shape == (1, 3, 32, 32)
    assert stream_image.min() >= -1.0 and stream_image.max() <= 1.0


def test_streamed_pipeline_tiny_ram_budget(tmp_path):
    """RAM cache far below the model size: evictions every fetch, still exact."""
    model_dir = _build_fake_model_dir(tmp_path)
    tok = MockTokenizer()

    streamed = DarlunQwenImagePipeline.from_pretrained(
        str(model_dir), stream=True, tokenizer=tok, ram_budget_gb=0.000001,
    )
    ref = DarlunQwenImagePipeline.from_pretrained(str(model_dir), stream=False, tokenizer=tok)

    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.MATH]), torch.no_grad():
        ref_image = ref.generate("a tiny cat", **GEN)
        stream_image = streamed.generate("a tiny cat", **GEN)

    assert torch.equal(ref_image, stream_image)
