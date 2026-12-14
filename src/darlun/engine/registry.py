"""Model registry — name → pipeline constructor, lazily imported.

The CLI/API resolve a model name here; heavy imports (torch model code)
happen only when a generation actually runs, keeping ``--help`` and
validation instant. Entries fill in as milestones land (M2: SDXL-Lightning,
M3: FLUX.1-schnell; SANA stretch).
"""

from __future__ import annotations

import importlib

# name -> (module, class, milestone)
_PIPELINES: dict[str, tuple[str, str, str]] = {
    "sdxl-lightning": ("darlun.engine.models.sdxl.pipeline", "SdxlLightningPipeline", "M2"),
    "flux-schnell": ("darlun.engine.models.flux1.pipeline", "Flux1SchnellPipeline", "M3"),
    "sana": ("darlun.engine.models.sana.pipeline", "SanaPipeline", "stretch"),
}


class EngineNotBuilt(RuntimeError):
    def __init__(self, name: str, milestone: str):
        super().__init__(
            f"engine for {name!r} not built yet (lands in {milestone} — see FLASH-PLAN.md §8)"
        )
        self.name = name
        self.milestone = milestone


def known_models() -> list[str]:
    return sorted(_PIPELINES)


def get_pipeline(name: str, variant: str | None = None, device: str | None = None):
    if name not in _PIPELINES:
        raise KeyError(f"unknown model {name!r}; known: {known_models()}")
    module_name, class_name, milestone = _PIPELINES[name]
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        if "darlun.engine.models" in str(e) or e.name and "darlun" in str(e.name):
            raise EngineNotBuilt(name, milestone) from e
        raise
    cls = getattr(module, class_name)
    return cls(variant=variant, device=device)