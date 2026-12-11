"""quantize_te: keys verbatim, skipped keys dropped, embed lossless, layers Q8.

Uses a tiny fake TE safetensors and reads the result back through the real
GgufSeeker (the path the loader will use), so it validates the contract the
loader depends on rather than just the file format.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import save_file  # noqa: E402

from darlun.engine.io.gguf_seeker import GgufSeeker  # noqa: E402
from darlun.tools.quantize_te import quantize_te  # noqa: E402


@pytest.fixture
def fake_te(tmp_path):
    d = tmp_path / "text_encoder"
    d.mkdir()
    sd = {
        "lm_head.weight": torch.randn(8, 6, dtype=torch.bfloat16),  # must be dropped
        "model.visual.blocks.0.weight": torch.randn(6, 6, dtype=torch.bfloat16),  # dropped
        "model.language_model.embed_tokens.weight": torch.randn(20, 8, dtype=torch.bfloat16),  # lossless
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),  # Q8
        "model.language_model.layers.0.input_layernorm.weight": torch.randn(8, dtype=torch.bfloat16),  # 1-D lossless
    }
    save_file(sd, d / "model.safetensors")
    return d


def test_converter_output_keys_and_sizes(fake_te):
    out = quantize_te(fake_te)
    assert out.exists()
    seeker = GgufSeeker(out)
    keys = set(seeker.keys())
    # skipped keys dropped; used keys kept verbatim
    assert "lm_head.weight" not in keys
    assert "model.visual.blocks.0.weight" not in keys
    assert "model.language_model.embed_tokens.weight" in keys
    assert "model.language_model.layers.0.self_attn.q_proj.weight" in keys
    assert "model.language_model.layers.0.input_layernorm.weight" in keys


def test_converter_roundtrips_layer_and_keeps_embed_exact(fake_te):
    orig = {}
    with __import__("safetensors").safe_open(str(fake_te / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            orig[k] = f.get_tensor(k).float()

    seeker = GgufSeeker(quantize_te(fake_te))
    q = seeker.get("model.language_model.layers.0.self_attn.q_proj.weight").float()
    rel = (q - orig["model.language_model.layers.0.self_attn.q_proj.weight"]).norm() / orig[
        "model.language_model.layers.0.self_attn.q_proj.weight"
    ].norm()
    assert rel < 5e-2  # layer weight is quantized (approximate)

    embed = seeker.get("model.language_model.embed_tokens.weight")
    torch.testing.assert_close(embed.float(), orig["model.language_model.embed_tokens.weight"], atol=0, rtol=0)
