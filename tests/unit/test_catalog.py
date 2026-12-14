"""Catalog — the single source of truth for tiers, steps, sources."""

import pytest

from darlun import catalog as catalog_mod
from darlun.catalog import load_catalog


def test_catalog_loads_and_validates():
    cat = load_catalog()
    assert set(cat["quality_map"]) == {"draft", "fast", "high"}
    assert set(cat["models"]) == {"flux-schnell", "sdxl-lightning", "sana"}


def test_every_model_has_steps_and_sources():
    cat = load_catalog()
    for name, entry in cat["models"].items():
        assert entry["steps"] <= 8, f"{name}: >8 steps breaks the latency budget"
        variants = entry.get("variants", {})
        assert variants, f"{name}: no variants"
        for vname, v in variants.items():
            sources = v.get("sources", [])
            assert sources, f"{name}/{vname}: no sources"
            for s in sources:
                assert "repo" in s, f"{name}/{vname}: source missing repo"


def test_quality_targets_exist():
    cat = load_catalog()
    for tier, model in cat["quality_map"].items():
        assert model in cat["models"], f"tier {tier} → unknown model {model}"


def test_validator_rejects_over_eight_steps():
    bad = {"quality_map": {"high": "m"}, "models": {"m": {"steps": 16}}}
    with pytest.raises(AssertionError, match="budget"):
        catalog_mod._validate(bad)


def test_validator_rejects_unknown_quality_target():
    bad = {"quality_map": {"high": "ghost"}, "models": {"m": {"steps": 4}}}
    with pytest.raises(AssertionError):
        catalog_mod._validate(bad)


def test_validator_rejects_missing_steps():
    bad = {"quality_map": {"high": "m"}, "models": {"m": {}}}
    with pytest.raises(AssertionError):
        catalog_mod._validate(bad)