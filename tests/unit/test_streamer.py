"""Unit tests: naive block streamer — meta-construct + streamed forward (M1).

The bit-identical invariant: streamed forward == resident forward, exactly.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from qi.engine.io.seekers import SafetensorsSeeker  # noqa: E402
from qi.engine.models.qwen_image.transformer import QwenImageTransformer  # noqa: E402
from qi.engine.runtime.streamer import NaiveBlockStreamer  # noqa: E402
from qi.harness.compare import assert_bit_exact  # noqa: E402

TINY = dict(
    patch_size=2, in_channels=16, out_channels=4, num_layers=2,
    attention_head_dim=10, num_attention_heads=2, joint_attention_dim=512,
    axes_dims_rope=(2, 4, 4),
)


def _write_weights(tmp_path):
    """Save a random-weight tiny transformer to disk; return the reference model."""
    ref = QwenImageTransformer(**TINY).eval()
    save_file(
        {k: v.detach().clone() for k, v in ref.state_dict().items()},
        tmp_path / "diffusion_pytorch_model.safetensors",
    )
    (tmp_path / "config.json").write_text(json.dumps(TINY))
    return ref


def _meta_model(tmp_path):
    config = json.loads((tmp_path / "config.json").read_text())
    with torch.device("meta"):
        return QwenImageTransformer.from_config_dict(config)


def _inputs(g):
    hidden = torch.randn(1, 4, 16, generator=g)
    enc = torch.randn(1, 6, 512, generator=g)
    mask = torch.ones(1, 6, dtype=torch.long)
    t = torch.tensor([500.0])
    return hidden, enc, mask, t, [(1, 2, 2)]


def test_meta_construction_is_zero_mem(tmp_path):
    _write_weights(tmp_path)
    model = _meta_model(tmp_path)
    assert all(p.is_meta for p in model.transformer_blocks.parameters())
    # computed tables survive meta construction on CPU
    assert model.pos_embed.pos_freqs.device.type == "cpu"


def test_streamed_forward_bit_exact(tmp_path):
    ref = _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    streamer = NaiveBlockStreamer(
        _meta_model(tmp_path), seeker, stream_prefixes=("transformer_blocks.",)
    )
    streamer.model.eval()

    g = torch.Generator().manual_seed(5)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        our_out = streamer.model(*inputs)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="streamer bit-exact")


def test_eviction_returns_blocks_to_meta(tmp_path):
    _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    model = _meta_model(tmp_path)
    streamer = NaiveBlockStreamer(model, seeker, stream_prefixes=("transformer_blocks.",))

    g = torch.Generator().manual_seed(6)
    with torch.no_grad():
        streamer.model(*_inputs(g))

    # every streamed block param is back on meta (VRAM/RAM freed)
    assert all(p.is_meta for p in model.transformer_blocks.parameters())
    # resident params stay real
    assert not model.img_in.weight.is_meta
    assert not model.norm_out.linear.weight.is_meta


def test_second_forward_still_bit_exact(tmp_path):
    """Repeated forwards (the denoise loop) re-materialize cleanly."""
    ref = _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    streamer = NaiveBlockStreamer(
        _meta_model(tmp_path), seeker, stream_prefixes=("transformer_blocks.",)
    )
    streamer.model.eval()
    g = torch.Generator().manual_seed(7)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        for _ in range(3):
            our_out = streamer.model(*inputs)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="streamer repeat forwards")


def test_unknown_prefix_raises(tmp_path):
    _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    with pytest.raises(ValueError, match="no streamed blocks"):
        NaiveBlockStreamer(_meta_model(tmp_path), seeker, stream_prefixes=("nonexistent.",))