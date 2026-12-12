"""FLUX.3 Image Klein engine components (KLEIN-PLAN.md §3).

The FLUX.3 transformer (`Flux3Transformer2DModel`) is Darlun's second engine,
ported bit-exact against diffusers ``main``. See ``transformer.py`` for the
architecture notes.
"""

from darlun.engine.models.flux.transformer import Flux3Transformer

__all__ = ["Flux3Transformer"]
