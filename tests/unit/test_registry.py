"""Registry — lazy pipeline resolution with honest 'not built yet' errors."""

import pytest

from darlun.engine.registry import EngineNotBuilt, get_pipeline, known_models


def test_known_models_lists_all_three():
    assert known_models() == ["flux-schnell", "sana", "sdxl-lightning"]


def test_unknown_model_raises_keyerror():
    with pytest.raises(KeyError, match="unknown model"):
        get_pipeline("stable-diffusion-1.5")


@pytest.mark.parametrize("name", ["sdxl-lightning", "flux-schnell", "sana"])
def test_unbuilt_engines_raise_engine_not_built(name):
    """Until M2/M3 land, resolution must fail with the milestone, not an
    ImportError traceback."""
    with pytest.raises(EngineNotBuilt) as ei:
        get_pipeline(name)
    assert ei.value.name == name
    assert ei.value.milestone