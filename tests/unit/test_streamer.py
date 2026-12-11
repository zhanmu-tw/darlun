"""Unit tests: naive block streamer — meta-construct + streamed forward (M1).

The bit-identical invariant: streamed forward == resident forward, exactly.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from darlun.engine.io.seekers import SafetensorsSeeker  # noqa: E402
from darlun.engine.models.qwen_image.transformer import QwenImageTransformer  # noqa: E402
from darlun.engine.runtime.streamer import NaiveBlockStreamer  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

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

def test_pin_set_all_blocks_resident(tmp_path):
    """A large VRAM budget pins every block; output stays bit-exact."""
    ref = _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    model = _meta_model(tmp_path)
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",),
        vram_budget_bytes=10 * 2**30,  # 10 GB -> pin all 2 blocks
    )
    assert streamer.pin_blocks == 2
    assert not model.transformer_blocks[0].attn.to_q.weight.is_meta
    assert not model.transformer_blocks[1].attn.to_q.weight.is_meta

    g = torch.Generator().manual_seed(9)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        our_out = streamer.model(*inputs)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="pin-all bit-exact")


def test_fully_pinned_flag(tmp_path):
    """fully_pinned is True only when no block is streamed."""
    from darlun.engine.runtime.streamer import _PIN_HEADROOM_BYTES

    _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    model = _meta_model(tmp_path)

    all_pinned = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",), vram_budget_bytes=10 * 2**30,
    )
    assert all_pinned.fully_pinned is True

    model2 = _meta_model(tmp_path)
    partial = NaiveBlockStreamer(
        model2, seeker, stream_prefixes=("transformer_blocks.",), vram_budget_bytes=0,
    )
    assert partial.fully_pinned is False


def test_pin_set_partial(tmp_path):
    """A budget that fits exactly one block pins block 0, streams block 1."""
    from darlun.engine.runtime.streamer import _PIN_HEADROOM_BYTES

    _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    model = _meta_model(tmp_path)
    block_bytes = sum(p.numel() * 4 for p in model.transformer_blocks[0].parameters())
    resident_bytes = sum(
        p.numel() * 4 for n, p in model.named_parameters() if not n.startswith("transformer_blocks.")
    )
    vram = resident_bytes + block_bytes + _PIN_HEADROOM_BYTES
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",), vram_budget_bytes=vram,
    )
    assert streamer.pin_blocks == 1
    assert not model.transformer_blocks[0].attn.to_q.weight.is_meta  # pinned
    assert model.transformer_blocks[1].attn.to_q.weight.is_meta        # streamed
    # and a forward still runs (block 0 resident, block 1 streams)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        streamer.model(*_inputs(g))
    assert model.transformer_blocks[1].attn.to_q.weight.is_meta  # streamed block evicted after


def test_offload_onload_pinned_roundtrip(tmp_path):
    """offload_pinned/onload_pinned are idempotent and preserve the forward."""
    ref = _write_weights(tmp_path)
    seeker = SafetensorsSeeker(tmp_path)
    model = _meta_model(tmp_path)
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",), vram_budget_bytes=10 * 2**30,
    )
    streamer.model.eval()
    streamer.offload_pinned()
    streamer.onload_pinned()
    g = torch.Generator().manual_seed(7)
    inputs = _inputs(g)
    with torch.no_grad():
        ref_out = ref(*inputs)
        our_out = streamer.model(*inputs)
    assert_bit_exact({"out": ref_out}, {"out": our_out}, context="offload/onload bit-exact")
