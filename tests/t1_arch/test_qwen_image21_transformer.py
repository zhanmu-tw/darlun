"""T1 oracle test: Qwen-Image-2.1 transformer — ours vs diffusers, bit-exact.

Tiny random-weight config; weights copied 1:1 from diffusers'
QwenImage21Transformer2DModel (identity keymap). Covers:
- state-dict key identity
- T2I joint sequence (text + target image slots)
- edit-shape joint sequence (condition image + target image blocks)
- padded vs unpadded text masks (mask=None and all-ones must agree)
- meta-device construction (streaming readiness)
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from darlun.engine.models.qwen_image21.transformer import QwenImage21Transformer  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

TINY = dict(
    patch_size=1, in_channels=16, out_channels=16, num_layers=2,
    attention_head_dim=10, num_attention_heads=2, context_in_dim=64,
    mlp_ratio=2, axes_dims_rope=(2, 4, 4), eps=1e-6, causal_condition=True,
)
# joint sequence: 6 text tokens + target (1,2,2)=4 latent tokens -> 1 slot
# img_mask spans the VLM sequence: 6 text positions + 1 target slot
IMG_MASK_T2I = torch.cat([torch.zeros(1, 6, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool)], dim=1)
IMG_SHAPES_T2I = [[(1, 2, 2)]]
# edit shape: the condition image's slot lives INSIDE the VLM sequence (position 2),
# the target slot is appended: [F,F,T,F,F,F] + [T] -> 2 slots -> 8 latent positions
IMG_MASK_EDIT = torch.cat(
    [torch.tensor([[False, False, True, False, False, False]]), torch.ones(1, 1, dtype=torch.bool)], dim=1
)
IMG_SHAPES_EDIT = [[(1, 2, 2), (1, 2, 2)]]


@pytest.fixture(scope="module")
def pair():
    from diffusers import QwenImage21Transformer2DModel

    ref = QwenImage21Transformer2DModel(**TINY).eval()
    ours = QwenImage21Transformer(**TINY).eval()
    ours.load_state_dict(ref.state_dict(), strict=True)
    return ref, ours


def _inputs(g, n_latents, img_mask, img_shapes):
    hidden = torch.randn(1, n_latents, TINY["in_channels"], generator=g)
    enc = torch.randn(1, 6, TINY["context_in_dim"], generator=g)
    timestep = torch.tensor([0.5])
    return hidden, enc, timestep, img_shapes, img_mask


def test_state_dict_keys_identical(pair):
    ref, ours = pair
    assert sorted(k for k, _ in ref.state_dict().items()) == sorted(k for k, _ in ours.state_dict().items())


def _run(ref, ours, hidden, enc, timestep, img_shapes, img_mask, enc_mask):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.MATH]), torch.no_grad():
        ref_out = ref(
            hidden_states=hidden,
            encoder_hidden_states=enc,
            timestep=timestep,
            img_shapes=img_shapes,
            img_mask=img_mask,
            encoder_hidden_states_mask=enc_mask,
            return_dict=False,
        )[0]
        our_out = ours(hidden, enc, timestep, img_shapes, img_mask, enc_mask)
    return ref_out, our_out


def test_forward_t2i_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(5)
    hidden, enc, timestep, shapes, mask = _inputs(g, 4, IMG_MASK_T2I, IMG_SHAPES_T2I)
    enc_mask = torch.ones(1, 6, dtype=torch.long)
    ref_out, our_out = _run(ref, ours, hidden, enc, timestep, shapes, mask, enc_mask)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="2.1 transformer T2I")


def test_forward_mask_none_matches_ones(pair):
    """All-ones text mask and mask=None must produce identical outputs."""
    ref, ours = pair
    g = torch.Generator().manual_seed(6)
    hidden, enc, timestep, shapes, mask = _inputs(g, 4, IMG_MASK_T2I, IMG_SHAPES_T2I)
    ones = torch.ones(1, 6, dtype=torch.long)
    r1, o1 = _run(ref, ours, hidden, enc, timestep, shapes, mask, ones)
    r2, o2 = _run(ref, ours, hidden, enc, timestep, shapes, mask, None)
    assert_bit_exact({"ones": r1, "none": r2}, {"ones": o1, "none": o2}, context="2.1 mask equivalence")
    assert_bit_exact({"out": r1}, {"out": r2}, context="2.1 mask=None vs ones (oracle self-check)")


def test_forward_padded_text_mask_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(7)
    hidden, enc, timestep, shapes, mask = _inputs(g, 4, IMG_MASK_T2I, IMG_SHAPES_T2I)
    # left-padded (2.1 trains with left padding): first two text positions invalid
    enc_mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
    ref_out, our_out = _run(ref, ours, hidden, enc, timestep, shapes, mask, enc_mask)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="2.1 padded text mask")


def test_forward_edit_shapes_bit_exact(pair):
    """Condition image + target image: two image blocks, segment boundaries differ."""
    ref, ours = pair
    g = torch.Generator().manual_seed(8)
    hidden, enc, timestep, shapes, mask = _inputs(g, 8, IMG_MASK_EDIT, IMG_SHAPES_EDIT)
    enc_mask = torch.ones(1, 6, dtype=torch.long)
    ref_out, our_out = _run(ref, ours, hidden, enc, timestep, shapes, mask, enc_mask)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="2.1 edit shapes")


def test_meta_construction_zero_mem():
    with torch.device("meta"):
        model = QwenImage21Transformer(**TINY)
    assert all(p.is_meta for p in model.transformer_blocks.parameters())
    # computed tables survive on CPU (streaming readiness)
    assert model.pos_embed.freqs[0].device.type == "cpu"
    assert model.time_text_embed.time_proj.freqs.device.type == "cpu"
