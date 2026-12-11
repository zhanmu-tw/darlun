"""Engine pipeline orchestration (DESIGN.md §3, §5).

The encode → denoise → decode loop over the streaming runtime. This module
defines the ``EngineBackend`` contract the product layer (server/, mcp/,
setup) talks to; implementations land with M0/M1.

Design rule: the product layer never touches engine internals — it only sees
this interface, so the streaming runtime can evolve without client churn.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EngineBackend(Protocol):
    """Minimal contract between the product layer and the engine."""

    def load(self, model_id: str) -> None:
        """Prepare a catalog entry for generation.

        On small-VRAM hardware nothing is fully resident: resident tensors go
        to VRAM, block weights stay on disk/RAM behind the seeker (DESIGN.md §5).
        """
        ...

    def generate(
        self,
        prompt: str,
        *,
        negative: str | None = None,
        steps: int | None = None,
        guidance: float | None = None,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> bytes:
        """Text-to-image. Returns PNG bytes."""
        ...

    def edit(
        self,
        prompt: str,
        images: list[bytes],
        *,
        steps: int | None = None,
        guidance: float | None = None,
        seed: int | None = None,
    ) -> bytes:
        """Image editing with reference image(s). Returns PNG bytes."""
        ...

    def unload(self) -> None:
        """Free engine resources (VRAM, RAM cache)."""
        ...