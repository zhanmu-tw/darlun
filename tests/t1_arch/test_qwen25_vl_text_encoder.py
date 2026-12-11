"""T1 oracle test: our Qwen2.5-VL text encoder vs transformers — bit-exact (DESIGN.md §4.5).

Tiny random-weight config on CPU. Weights copy 1:1 from
``Qwen2_5_VLTextModel`` (identity keymap by design). Both SDPA paths are
covered: unpadded (mask None -> is_causal + enable_gqa) and padded
(bool 4D mask -> repeat_kv).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", reason="oracle dependency (dev extra)")

from darlun.engine.models.text_encoder.qwen25_vl import Qwen2_5VLTextEncoder  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# head_dim=128 matches the default mrope_section [16,24,24] (sums to 64 = 128//2);
# GQA exercised via 4 query heads / 2 kv heads.
TINY = dict(
    vocab_size=97,
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=128,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    pad_token_id=0,
)


@pytest.fixture(scope="module")
def pair():
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    ref = Qwen2_5_VLTextModel(Qwen2_5_VLTextConfig(**TINY)).eval()
    ours = Qwen2_5VLTextEncoder(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    return ref, ours


def _run(pair, ids, am):
    ref, ours = pair
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(ids, attention_mask=am).last_hidden_state
        our_out = ours(ids, am)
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