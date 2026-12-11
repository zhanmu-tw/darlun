"""T1 oracle test: our Qwen-Image transformer vs diffusers — bit-exact (DESIGN.md §4.5).

Tiny random-weight config on CPU. Weights are copied 1:1 between the two models
(parameter names are diffusers-compatible by design => identity keymap), both
consume identical inputs, and outputs must match bit-for-bit. Any future change
to our implementation (streaming, kernels, quantization) must keep this green —
that is the invariant the whole engine rests on.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from diffusers import QwenImageTransformer2DModel  # noqa: E402

from darlun.engine.models.qwen_image.transformer import QwenImageTransformer  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

# inner_dim = 2*10 = 20; rope axes 2+4+4 = 10 = head_dim; img seq = 1*4*4 = 16
TINY = dict(
    patch_size=2,
    in_channels=8,
    out_channels=2,
    num_layers=2,
    attention_head_dim=10,
    num_attention_heads=2,
    joint_attention_dim=16,
    axes_dims_rope=(2, 4, 4),
)


@pytest.fixture(scope="module")
def pair():
    ref = QwenImageTransformer2DModel(**TINY)
    ours = QwenImageTransformer(**TINY)
    ours.load_state_dict(ref.state_dict(), strict=True)  # raises on any key/shape mismatch
    return ref, ours


def _inputs(g: torch.Generator):
    hidden = torch.randn(1, 16, TINY["in_channels"], generator=g)
    enc = torch.randn(1, 6, TINY["joint_attention_dim"], generator=g)
    mask = torch.ones(1, 6, dtype=torch.long)  # int mask like pipelines pass; models normalize to bool
    timestep = torch.tensor([500.0])
    img_shapes = [(1, 4, 4)]
    return hidden, enc, mask, timestep, img_shapes


def test_state_dict_keys_identical(pair):
    """Identity keymap guarantee: original HF shards will load with zero remapping."""
    ref, ours = pair
    assert set(ref.state_dict().keys()) == set(ours.state_dict().keys())


def test_forward_bit_exact(pair):
    ref, ours = pair
    g = torch.Generator().manual_seed(42)
    hidden, enc, mask, timestep, img_shapes = _inputs(g)

    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(hidden, enc, mask, timestep, img_shapes=img_shapes).sample
        our_out = ours(hidden, enc, mask, timestep, img_shapes=img_shapes)

    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 tiny Qwen-Image forward")


def test_forward_bit_exact_padded_mask(pair):
    """Partial padding in the text mask must behave identically."""
    ref, ours = pair
    g = torch.Generator().manual_seed(7)
    hidden, enc, _, timestep, img_shapes = _inputs(g)
    mask = torch.zeros(1, 6, dtype=torch.long)
    mask[0, :4] = 1  # only first 4 text tokens valid

    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        ref_out = ref(hidden, enc, mask, timestep, img_shapes=img_shapes).sample
        our_out = ours(hidden, enc, mask, timestep, img_shapes=img_shapes)

    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="T1 padded-mask forward")