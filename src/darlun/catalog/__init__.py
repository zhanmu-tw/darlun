"""Catalog — the model registry data (FLASH-PLAN.md §4).

``catalog/models.yaml`` lives inside the package (installed with pip); this
module loads + validates it. The catalog is the single source of truth for:
quality→model mapping, distilled step counts, memory layouts, and weight
sources (repo + file per variant).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_CATALOG_PATH = Path(__file__).parent / "models.yaml"


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    with open(_CATALOG_PATH) as fh:
        cat = yaml.safe_load(fh)
    _validate(cat)
    return cat


def _validate(cat: dict) -> None:
    assert "quality_map" in cat and "models" in cat, "catalog needs quality_map + models"
    for tier, model in cat["quality_map"].items():
        assert model in cat["models"], f"quality {tier!r} maps to unknown model {model!r}"
    for name, entry in cat["models"].items():
        assert "steps" in entry, f"model {name!r} missing steps"
        assert entry["steps"] <= 8, f"model {name!r} has {entry['steps']} steps (>8 breaks budget)"


def model_names() -> list[str]:
    return sorted(load_catalog()["models"])