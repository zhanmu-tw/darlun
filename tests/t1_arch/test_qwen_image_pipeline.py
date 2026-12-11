"""T1 oracle test: FULL Qwen-Image pipeline — ours vs diffusers, bit-exact (DESIGN.md §4.5).

Tiny random-weight components, aligned so the pieces fit together:
  text encoder hidden 512 == transformer joint_attention_dim 512
  VAE z_dim 4 * patch^2(4) == transformer in_channels 16
  image 32x32 -> latent 4x4 -> packed 2x2 = 4 tokens

Weights are copied 1:1 from the oracle-side modules (identity keymaps proven by
the component T1 tests). Both pipelines share one mock tokenizer and one seed.
The whole chain is covered: prompt recipe -> schedule -> denoise loop ->
true-CFG norm rescale -> euler steps -> unpack -> latent denorm -> VAE decode.

Comparison point: diffusers output_type='pt' returns the denormalized [0,1]
tensor; our 'pt' returns the raw [-1,1] decode, denormalized here identically.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from darlun.engine.models.qwen_image.transformer import QwenImageTransformer  # noqa: E402
from darlun.engine.models.sampler.flow_match_euler import FlowMatchEulerSchedule  # noqa: E402
from darlun.engine.models.text_encoder.qwen25_vl import Qwen2_5VLTextEncoder  # noqa: E402
from darlun.engine.models.vae.qwen_image_vae import QwenImageVAE  # noqa: E402
from darlun.engine.qwen_image_pipeline import DarlunQwenImagePipeline  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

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
    latents_mean=[0.1] * 4, latents_std=[1.3] * 4,  # non-trivial: exercises latent denorm
)
SCHED_CFG = dict(
    num_train_timesteps=1000, shift=1.0, shift_terminal=0.02,
    base_image_seq_len=256, max_image_seq_len=8192, base_shift=0.5, max_shift=0.9,
    use_dynamic_shifting=True, time_shift_type="exponential", invert_sigmas=False,
    use_karras_sigmas=False, use_exponential_sigmas=False, use_beta_sigmas=False,
    stochastic_sampling=False,
)
IMAGE = 32  # -> h_lat = 2*(32//16) = 4 -> packed 2x2 = 4 tokens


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


@pytest.fixture(scope="module")
def pipelines():
    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        QwenImagePipeline,
        QwenImageTransformer2DModel,
    )
    from transformers import Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLTextConfig,
        Qwen2_5_VLVisionConfig,
    )

    # --- oracle side ---
    text_cfg = Qwen2_5_VLTextConfig(**TEXT_CFG)
    vis_cfg = Qwen2_5_VLVisionConfig(
        depth=2, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=14,
        spatial_merge_size=2, temporal_patch_size=2, in_channels=3, out_hidden_size=512,
    )
    vl = Qwen2_5_VLForConditionalGeneration(
        Qwen2_5_VLConfig(text_config=text_cfg, vision_config=vis_cfg)
    ).eval()
    ref_tf = QwenImageTransformer2DModel(**TRANSFORMER_CFG).eval()
    ref_vae = AutoencoderKLQwenImage(**VAE_CFG).eval()
    ref_sched = FlowMatchEulerDiscreteScheduler.from_config(SCHED_CFG)
    tok = MockTokenizer()
    ref_pipe = QwenImagePipeline(
        scheduler=ref_sched, vae=ref_vae, text_encoder=vl, tokenizer=tok, transformer=ref_tf
    )

    # --- ours, weights copied 1:1 from the oracle side ---
    our_te = Qwen2_5VLTextEncoder(**TEXT_CFG).eval()
    our_te.load_state_dict(vl.model.language_model.state_dict(), strict=True)
    our_tf = QwenImageTransformer(**TRANSFORMER_CFG).eval()
    our_tf.load_state_dict(ref_tf.state_dict(), strict=True)
    our_vae = QwenImageVAE(**VAE_CFG).eval()
    our_vae.load_state_dict(ref_vae.state_dict(), strict=True)
    our_pipe = DarlunQwenImagePipeline(
        our_tf, our_te, tok, our_vae,
        schedule=FlowMatchEulerSchedule.from_config_dict(SCHED_CFG),
        device="cpu",
    )
    return ref_pipe, our_pipe


PROMPT = "a fox in the snow"


def _run(ref_pipe, our_pipe, seed: int, steps: int, negative: str | None):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref_pipe(
            PROMPT, height=IMAGE, width=IMAGE, num_inference_steps=steps,
            true_cfg_scale=4.0, negative_prompt=negative, generator=g, output_type="pt",
        ).images
        our_raw = our_pipe.generate(
            PROMPT, height=IMAGE, width=IMAGE, num_inference_steps=steps,
            true_cfg_scale=4.0, negative_prompt=negative, seed=seed, output_type="pt",
        )
        our_out = (our_raw * 0.5 + 0.5).clamp(0, 1)  # diffusers 'pt' is denormalized
    return ref_out, our_out


def test_pipeline_bit_exact_single_pass(pipelines):
    """No negative prompt -> single pass (diffusers default behavior)."""
    ref_out, our_out = _run(*pipelines, seed=42, steps=4, negative=None)
    assert ref_out.shape == our_out.shape == (1, 3, IMAGE, IMAGE)
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 pipeline, single pass")


def test_pipeline_bit_exact_true_cfg(pipelines):
    """Negative prompt + true_cfg_scale=4 -> CFG with per-token norm rescale."""
    ref_out, our_out = _run(*pipelines, seed=7, steps=4, negative="blurry, low quality")
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 pipeline, true-CFG")


def test_pipeline_seeds_reproduce(pipelines):
    """Same seed -> same image (determinism contract)."""
    _, first = _run(*pipelines, seed=123, steps=3, negative=None)
    _, second = _run(*pipelines, seed=123, steps=3, negative=None)
    assert_bit_exact({"img": first}, {"img": second}, context="T1 pipeline seed reproducibility")