"""VRAM arena — one reservation, named slots, no per-tensor churn (spec §6.3).

The engine allocates a single flat buffer per model and places every component
at a precomputed, 256-byte-aligned offset as a *view* into it. Consequences:

- steady state performs zero cudaMalloc churn (all allocations happen once,
  at load);
- total residency is known before the first byte is streamed (the arena plan
  is the memory-layout contract of spec §5);
- fragmentation is impossible — the arena is exactly the size of the model.

Device-agnostic by construction: ``device="cpu"`` arenas exercise the same
plan/allocate/view logic in unit tests; CUDA is the serving target.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ALIGN = 256  # bytes; CUDA-alignment friendly for vectorized kernels


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


@dataclass(frozen=True)
class Slot:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset: int  # bytes into the flat buffer
    nbytes: int


class Arena:
    """Plan → allocate-once → view access.

    Usage::

        arena = Arena("cuda")
        arena.plan("blocks.0.to_q.weight", (4096, 4096), torch.float16)
        ...
        arena.allocate()
        w = arena["blocks.0.to_q.weight"]   # view; writes land in the arena
    """

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self._specs: list[tuple[str, tuple[int, ...], torch.dtype]] = []
        self._slots: dict[str, Slot] = {}
        self._views: dict[str, torch.Tensor] = {}
        self._flat: torch.Tensor | None = None

    # -- planning ----------------------------------------------------------

    def plan(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Slot:
        if name in self._slots:
            raise KeyError(f"arena slot {name!r} already planned")
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = _align(numel * dtype.itemsize)
        offset = _align(sum(s.nbytes for s in self._slots.values()))
        slot = Slot(name, tuple(shape), dtype, offset, nbytes)
        self._slots[name] = slot
        self._specs.append((name, tuple(shape), dtype))
        return slot

    @property
    def planned_bytes(self) -> int:
        return sum(s.nbytes for s in self._slots.values())

    @property
    def names(self) -> list[str]:
        return [s.name for s in self._slots.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._slots

    # -- allocation ----------------------------------------------------------

    def allocate(self) -> int:
        """One flat allocation on the target device. Returns bytes reserved."""
        if self._flat is not None:
            return self._flat.numel()
        total = self.planned_bytes
        if total == 0:
            self._flat = torch.empty(0, dtype=torch.uint8, device=self.device)
            return 0
        self._flat = torch.empty(total, dtype=torch.uint8, device=self.device)
        return total

    def _view(self, slot: Slot) -> torch.Tensor:
        assert self._flat is not None, "allocate() before accessing slots"
        numel = 1
        for d in slot.shape:
            numel *= d
        raw = self._flat[slot.offset : slot.offset + slot.nbytes]
        # trim padding back to the exact tensor size
        return raw[: numel * slot.dtype.itemsize].view(slot.dtype).view(slot.shape)

    def __getitem__(self, name: str) -> torch.Tensor:
        if name not in self._views:
            self._views[name] = self._view(self._slots[name])
        return self._views[name]

    def slot(self, name: str) -> Slot:
        return self._slots[name]

    # -- introspection -------------------------------------------------------

    def stats(self) -> dict:
        out = {
            "device": str(self.device),
            "planned_mb": round(self.planned_bytes / 2**20, 1),
            "slots": len(self._slots),
            "allocated": self._flat is not None,
        }
        if self._flat is not None and self.device.type == "cuda":
            out["reserved_mb"] = round(self._flat.numel() / 2**20, 1)
        return out

    def free(self) -> None:
        self._views.clear()
        self._flat = None
        self._slots.clear()
        self._specs.clear()