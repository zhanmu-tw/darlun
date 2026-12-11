"""Unit: our _to_pil postprocess vs diffusers VaeImageProcessor — byte-exact."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from diffusers.image_processor import VaeImageProcessor  # noqa: E402

from darlun.engine.qwen_image_pipeline import DarlunQwenImagePipeline  # noqa: E402


def test_to_pil_byte_exact():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 8, 8, generator=g) * 2 - 1  # [-1, 1] like VAE decode output

    ref = VaeImageProcessor(vae_scale_factor=8).postprocess(x, output_type="pil")
    ours = DarlunQwenImagePipeline._to_pil(x)

    assert len(ref) == len(ours) == 2
    for r, o in zip(ref, ours):
        assert np.array_equal(np.array(r.convert("RGB")), np.array(o.convert("RGB")))


def test_to_pil_extremes_clamp():
    """Values outside [-1,1] must clamp like diffusers' denormalize."""
    x = torch.full((1, 3, 4, 4), 3.0)  # way above 1
    ref = VaeImageProcessor(vae_scale_factor=8).postprocess(x, output_type="pil")
    ours = DarlunQwenImagePipeline._to_pil(x)
    assert np.array_equal(np.array(ref[0].convert("RGB")), np.array(ours[0].convert("RGB")))
    assert np.array(ours[0]).max() == 255