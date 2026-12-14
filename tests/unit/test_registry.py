"""Registry — lazy pipeline resolution with honest 'not built yet' errors."""

import importlib

import pytest

from darlun.engine.registry import EngineNotBuilt, get_pipeline, known_models


def test_known_models_lists_all_three():
    assert known_models() == ["flux-schnell", "sana", "sdxl-lightning"]


def test_unknown_model_raises_keyerror():
    with pytest.raises(KeyError, match="unknown model"):
        get_pipeline("stable-diffusion-1.5")


@pytest.mark.parametrize("name", ["flux-schnell", "sana"])
def test_unbuilt_engines_raise_engine_not_built(name):
    """Until M3/stretch land, resolution must fail with the milestone, not an
    ImportError traceback."""
    with pytest.raises(EngineNotBuilt) as ei:
        get_pipeline(name)
    assert ei.value.name == name
    assert ei.value.milestone


def test_sdxl_module_resolves_without_constructing():
    """M2 landed: the module imports (torch only — diffusers/transformers are
    lazy inside __init__), and the class carries the protocol attributes.
    Construction needs weights, so we stop at the class."""
    mod = importlib.import_module("darlun.engine.models.sdxl.pipeline")
    cls = mod.SdxlLightningPipeline
    assert cls.name == "sdxl-lightning"
    assert cls.steps_default == 4
    assert cls.max_steps == 8
    for method in ("encode", "denoise", "decode"):
        assert callable(getattr(cls, method))