"""T1 oracle test: FULL Qwen-Image-2.1 pipeline — ours vs diffusers, bit-exact.

Tiny random-weight components, aligned so the pieces fit together:
  text encoder hidden 64 == transformer context_in_dim 64
  VAE z_dim 8 == transformer in_channels/out_channels 8 (patch_size 1)
  VAE spatial compression 4 (tiny dim_mult [1,2,2]) — diffusers' pipeline
  hardcodes vae_scale_factor=16, so the oracle instance is patched to 4.
  image 32x32 -> latent grid 8x8 -> 64 target tokens (RGBA 4-channel out)

Both pipelines share one MockProcessor (character-level, LEFT padding, chat
template for the derived drop_idx) and one seed. The whole chain is covered:
template -> processor -> TE pre-norm hidden -> masked gather + drop ->
schedule (dynamic-mu) -> denoise loop (timestep/1000, plain CFG combination)
-> unpack -> latent denorm (z*std+mean) -> VAE decode (clamped).

The oracle runs with use_kv_cache=False: diffusers documents cache on/off as
ULP-level different in reduced precision, and our port has no cache (M2).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")
pytest.importorskip("transformers", reason="oracle dependency (dev extra)")

from darlun.engine.models.qwen_image21.transformer import QwenImage21Transformer  # noqa: E402
from darlun.engine.models.sampler.flow_match_euler import FlowMatchEulerSchedule  # noqa: E402
from darlun.engine.models.text_encoder.qwen3vl import Qwen3VLTextEncoder  # noqa: E402
from darlun.engine.models.vae.qwen_image21_vae import QwenImage21VAE  # noqa: E402
from darlun.engine.qwen_image21_pipeline import DarlunQwenImage21Pipeline  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

TEXT_CFG = dict(
    vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
    rope_theta=5000000.0, mrope_section=(6, 5, 5), attention_bias=False, pad_token_id=None,
)
TRANSFORMER_CFG = dict(
    patch_size=1, in_channels=8, out_channels=8, num_layers=2,
    attention_head_dim=10, num_attention_heads=2, context_in_dim=64,
    mlp_ratio=2, axes_dims_rope=(2, 4, 4), eps=1e-6, causal_condition=True,
)
VAE_CFG = dict(
    base_dim=16, decoder_base_dim=None, z_dim=8, dim_mult=[1, 2, 2], num_res_blocks=1,
    attn_scales=[], temperal_downsample=[False, False], dropout=0.0, is_residual=True,
    in_channels=4, out_channels=4, scale_factor_spatial=4,
    latents_mean=[0.1] * 8, latents_std=[1.3] * 8,  # non-trivial: exercises denorm
)
# Qwen/Qwen-Image-2.1 scheduler/scheduler_config.json
SCHED_CFG = dict(
    num_train_timesteps=1000, shift=1.0, shift_terminal=0.02,
    base_image_seq_len=256, max_image_seq_len=8192, base_shift=0.5, max_shift=0.9,
    use_dynamic_shifting=True, time_shift_type="exponential", invert_sigmas=False,
    use_karras_sigmas=False, use_exponential_sigmas=False, use_beta_sigmas=False,
    stochastic_sampling=False,
)
# Qwen/Qwen-Image-2.1-Turbo sample_sigmas (model_index.json)
TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
IMAGE = 32  # -> latent 8x8 (compression 4) -> 64 target tokens


class MockBatch:
    def __init__(self, ids, mask):
        self.input_ids = ids
        self.attention_mask = mask

    def to(self, device):
        return self


def _char_ids(text: str) -> list[int]:
    return [(ord(c) * 7) % 89 + 1 for c in text]


IMG_TOKEN_ID = 90  # outside the char-id range 1..89; never collides with text


class MockTokenizer:
    def encode(self, text: str) -> list[int]:
        if text == "<|image_pad|>":
            return [IMG_TOKEN_ID]
        return _char_ids(text)


class MockProcessor:
    """Character-level stand-in for Qwen3VLProcessor: LEFT padding, chat
    template for the derived drop_idx (mirrors diffusers' usage)."""

    def __init__(self):
        self.tokenizer = MockTokenizer()

    def apply_chat_template(self, messages, tokenize=True, return_dict=False):
        content = messages[0]["content"][0]["text"]
        chat = f"<|im_start|>system\n{content}<|im_end|>\n"
        return [_char_ids(chat)]

    def __call__(self, images=None, text=None, padding=True, padding_side="left", return_tensors="pt"):
        # mirrors Qwen3VLProcessor: `images` is the FIRST positional param, so
        # a pipeline passing text positionally would be a bug (text lands in
        # `images`); text must be passed as `text=...`
        assert images is None, "text was passed positionally into `images`"
        rows = [_char_ids(t) for t in (text or [])]
        width = max(len(r) for r in rows)
        padded, masks = [], []
        for r in rows:
            pad = [0] * (width - len(r))
            if padding_side == "left":
                padded.append(pad + r)
                masks.append([0] * len(pad) + [1] * len(r))
            else:
                padded.append(r + pad)
                masks.append([1] * len(r) + [0] * len(pad))
        return MockBatch(torch.tensor(padded, dtype=torch.long), torch.tensor(masks, dtype=torch.long))


@pytest.fixture(scope="module")
def pipelines():
    from diffusers import (
        AutoencoderKLQwenImage21,
        FlowMatchEulerDiscreteScheduler,
        QwenImage21Pipeline,
        QwenImage21Transformer2DModel,
    )
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    # --- oracle side ---
    from transformers.models.qwen3_vl.configuration_qwen3_vl import (
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLVisionConfig,
    )
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

    te_cfg = Qwen3VLTextConfig(**{k: v for k, v in TEXT_CFG.items() if k != "mrope_section"})
    te_cfg.rope_parameters["mrope_section"] = list(TEXT_CFG["mrope_section"])
    # the diffusers pipeline walks text_encoder.model.language_model (and hooks
    # its norm), so the oracle is the full conditional-generation wrapper —
    # same pattern as the original qwen25 T1 pipeline test
    vis_cfg = Qwen3VLVisionConfig(
        depth=2, hidden_size=16, intermediate_size=32, num_heads=2, patch_size=14,
        spatial_merge_size=2, temporal_patch_size=2, in_channels=3, out_hidden_size=64,
    )
    ref_vl = Qwen3VLForConditionalGeneration(
        Qwen3VLConfig(text_config=te_cfg, vision_config=vis_cfg)
    ).eval()
    # NOTE: no manual norm hook here — diffusers' pipeline registers its own
    # unnormalize hook per call (text_model.norm -> returns the module input)
    ref_tf = QwenImage21Transformer2DModel(**TRANSFORMER_CFG).eval()
    ref_vae = AutoencoderKLQwenImage21(**VAE_CFG).eval()
    ref_sched = FlowMatchEulerDiscreteScheduler.from_config(SCHED_CFG)
    proc = MockProcessor()
    ref_pipe = QwenImage21Pipeline(
        scheduler=ref_sched, vae=ref_vae, text_encoder=ref_vl, processor=proc, transformer=ref_tf
    )
    # diffusers hardcodes vae_scale_factor=16; tiny VAE compresses 4x
    ref_pipe.vae_scale_factor = 4

    # --- ours, weights copied 1:1 from the oracle side ---
    our_te = Qwen3VLTextEncoder(**TEXT_CFG).eval()
    our_te.load_state_dict(ref_vl.model.language_model.state_dict(), strict=True)
    our_tf = QwenImage21Transformer(**TRANSFORMER_CFG).eval()
    our_tf.load_state_dict(ref_tf.state_dict(), strict=True)
    our_vae = QwenImage21VAE(**VAE_CFG).eval()
    our_vae.load_state_dict(ref_vae.state_dict(), strict=True)
    our_pipe = DarlunQwenImage21Pipeline(
        our_tf, our_te, proc, our_vae,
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
            true_cfg_scale=4.0 if negative else 1.0, negative_prompt=negative,
            generator=g, output_type="pt", use_kv_cache=False,
        ).images
        our_raw = our_pipe.generate(
            PROMPT, height=IMAGE, width=IMAGE, num_inference_steps=steps,
            true_cfg_scale=4.0 if negative else 1.0, negative_prompt=negative,
            seed=seed, output_type="pt",
        )
        our_out = (our_raw * 0.5 + 0.5).clamp(0, 1)  # diffusers 'pt' is denormalized
    return ref_out, our_out


def test_pipeline_bit_exact_single_pass(pipelines):
    ref_out, our_out = _run(*pipelines, seed=42, steps=4, negative=None)
    assert ref_out.shape == our_out.shape == (1, 4, IMAGE, IMAGE)  # RGBA
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 2.1 pipeline, single pass")


def test_pipeline_bit_exact_true_cfg(pipelines):
    """2.1 true-CFG: plain combination (no per-token norm rescale)."""
    ref_out, our_out = _run(*pipelines, seed=7, steps=4, negative="blurry, low quality")
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 2.1 pipeline, true-CFG")


def test_pipeline_seeds_reproduce(pipelines):
    _, first = _run(*pipelines, seed=123, steps=3, negative=None)
    _, second = _run(*pipelines, seed=123, steps=3, negative=None)
    assert_bit_exact({"img": first}, {"img": second}, context="T1 2.1 seed reproducibility")


def test_pipeline_turbo_sigmas_bit_exact(pipelines):
    """Turbo path: explicit sample_sigmas grid, no dynamic mu, no terminal stretch."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    turbo_cfg = dict(SCHED_CFG, shift_terminal=None, use_dynamic_shifting=False)
    ref_pipe, our_pipe = pipelines

    # swap in the turbo schedule on both sides (same pipeline objects, new schedulers)
    ref_pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(turbo_cfg)
    ref_pipe.register_to_config(sample_sigmas=TURBO_SIGMAS)
    our_pipe.schedule = FlowMatchEulerSchedule.from_config_dict(turbo_cfg)
    our_pipe.sample_sigmas = TURBO_SIGMAS

    g = torch.Generator().manual_seed(11)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref_pipe(
            PROMPT, height=IMAGE, width=IMAGE, generator=g,
            output_type="pt", use_kv_cache=False,
        ).images
        our_raw = our_pipe.generate(PROMPT, height=IMAGE, width=IMAGE, seed=11, output_type="pt")
        our_out = (our_raw * 0.5 + 0.5).clamp(0, 1)

    assert len(ref_out.shape) == 4
    assert_bit_exact({"image": ref_out}, {"image": our_out}, context="T1 2.1 pipeline, turbo sigmas")
