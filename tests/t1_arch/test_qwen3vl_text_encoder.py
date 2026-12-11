"""T1 oracle test: our Qwen3-VL text encoder vs transformers — bit-exact (DESIGN.md §4.5).

Tiny random-weight config on CPU. Weights copy 1:1 from ``Qwen3VLTextModel``
(identity keymap by design — the full-checkpoint ``model.language_model.``
prefix is the loader's concern). Both SDPA paths are covered: unpadded
(mask None -> is_causal + enable_gqa) and padded (bool 4D mask -> repeat_kv).
Qwen3-specific coverage: per-head QK-norm, default rope (theta 5e6), and the
PRE-final-norm output convention — the oracle gets the same forward hook
diffusers' pipeline_qwenimage21.py registers on the final norm (return the
module's input), so both sides must produce the last decoder layer's output
before the final RMSNorm, bit-exactly.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", reason="oracle dependency (dev extra)")

from darlun.engine.models.text_encoder.qwen3vl import Qwen3VLTextEncoder  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# head_dim=64 exercises QK-norm + GQA (4 query heads / 2 kv heads).
TINY = dict(
    vocab_size=97,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    rms_norm_eps=1e-6,
    rope_theta=5000000.0,
    mrope_section=(24, 20, 20),
    attention_bias=False,
    pad_token_id=None,
)


@pytest.fixture(scope="module")
def pair():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    cfg = Qwen3VLTextConfig(**{k: v for k, v in TINY.items() if k != "mrope_section"})
    # mrope_section rides along in rope_parameters — where the oracle reads it
    cfg.rope_parameters["mrope_section"] = list(TINY["mrope_section"])
    ref = Qwen3VLTextModel(cfg).eval()
    ours = Qwen3VLTextEncoder(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    # Replicate diffusers' pipeline_qwenimage21.py: hook the final norm to
    # return its INPUT, so the oracle's last_hidden_state is the PRE-norm
    # last decoder layer output — what the Qwen-Image-2.1 transformer wants.
    ref.norm.register_forward_hook(lambda m, inp, out: inp[0])
    return ref, ours


def _run(pair, ids, am):
    ref, ours = pair
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(ids, attention_mask=am).last_hidden_state
        our_out = ours(ids, am)  # default: pre-final-norm, pipeline convention
    return ref_out, our_out


def test_keymap_identity(pair):
    """Identity keymap guarantee: TextModel weights load with zero remapping."""
    ref, ours = pair
    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())


def test_forward_bit_exact_no_padding(pair):
    """All-ones mask -> mask None -> is_causal + native enable_gqa path."""
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 97, (2, 10), generator=g)
    am = torch.ones(2, 10, dtype=torch.long)
    ref_out, our_out = _run(pair, ids, am)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 text encoder, unpadded")


def test_forward_bit_exact_with_padding(pair):
    """Padded mask -> bool 4D causal+padding mask -> repeat_kv path."""
    g = torch.Generator().manual_seed(2)
    ids = torch.randint(1, 97, (2, 12), generator=g)
    am = torch.ones(2, 12, dtype=torch.long)
    am[0, 9:] = 0
    am[1, 11:] = 0
    ref_out, our_out = _run(pair, ids, am)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 text encoder, padded")


def test_forward_bit_exact_single_short(pair):
    """Single short sequence (the common single-prompt case)."""
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, 97, (1, 7), generator=g)
    am = torch.ones(1, 7, dtype=torch.long)
    ref_out, our_out = _run(pair, ids, am)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 text encoder, single")


def test_forward_bit_exact_none_mask(pair):
    """attention_mask=None must behave like all-ones (same is_causal path)."""
    g = torch.Generator().manual_seed(4)
    ids = torch.randint(1, 97, (2, 8), generator=g)
    ref, ours = pair
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(ids, attention_mask=None).last_hidden_state
        our_out = ours(ids, None)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 text encoder, mask=None")


def test_pre_norm_output_convention(pair):
    """Default forward output is the PRE-final-norm decoder output (the
    Qwen-Image-2.1 pipeline convention), and final_norm=True gives the plain
    transformers post-norm last_hidden_state — both bit-exact vs the oracle.
    """
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(1, 97, (1, 6), generator=g)
    ref, ours = pair
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        our_pre = ours(ids, None)                # default: pre-norm
        our_post = ours(ids, None, final_norm=True)
        # hook-free oracle post-norm output: call the norm's forward directly
        # (bypasses the registered hook, which would return its input)
        oracle_pre = ref(ids, attention_mask=None).last_hidden_state  # hooked -> pre-norm
        oracle_post = ref.norm.forward(oracle_pre)

    assert_bit_exact({"out": our_pre}, {"out": oracle_pre}, context="T1 pre-norm convention")
    assert_bit_exact({"out": our_post}, {"out": oracle_post}, context="T1 final_norm=True")
    # sanity: pre != post (the final norm genuinely runs)
    assert not torch.equal(our_pre, our_post)


def test_meta_device_construction():
    """Streaming-engine requirement: meta-device construction leaves every
    parameter on meta while computed tables (inv_freq) land on CPU."""
    with torch.device("meta"):
        model = Qwen3VLTextEncoder(**TINY)
    assert all(p.is_meta for p in model.parameters())
    assert model.rotary_emb.inv_freq.device.type == "cpu"
    assert not model.rotary_emb.inv_freq.is_meta
