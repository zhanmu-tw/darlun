"""Streaming weight loader — disk → VRAM arena, zero full-file staging.

Spec §5/§6: weights stream from disk/network directly into VRAM; no CPU copy
is ever materialized beyond one tensor at a time; page cache is dropped after
read (``POSIX_FADV_DONTNEED``). Peak host RAM during load ≈ largest single
tensor + ring (tracked per file; transient budget 2GB, spec §2).

Two formats:
- **safetensors** — mmap-backed per-tensor views (``safe_open``), copied
  H2D into arena slots, source pages dropped after the pass.
- **GGUF** — ``GgufFile`` header + per-tensor dequant (Q4_K/Q5_K/Q6_K/Q8_0
  and lossless passthrough) into arena slots.

The arena is planned from file headers *before* allocation, so total
residency is known up front (the layout contract of spec §5).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .arena import Arena
from .io.gguf import GgufFile
from .watchdog import read_rss_mb

KeyMap = dict[str, str] | None  # {arena_name: source_key}; None = identity


@dataclass
class LoadReport:
    path: str
    format: str
    tensors: int = 0
    bytes: int = 0
    seconds: float = 0.0
    rss_start_mb: int = 0
    rss_end_mb: int = 0
    largest_tensor_mb: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "path": self.path, "format": self.format, "tensors": self.tensors,
            "mb": round(self.bytes / 2**20, 1), "seconds": round(self.seconds, 2),
            "rss_start_mb": self.rss_start_mb, "rss_end_mb": self.rss_end_mb,
            "largest_tensor_mb": round(self.largest_tensor_mb, 1),
            "notes": self.notes,
        }


def _fadvise_dontneed(path: str | Path) -> None:
    """Drop this file's page-cache pages (spec §5: don't grow buff/cache)."""
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass  # non-Linux / unsupported fs — best effort


# -- planning ------------------------------------------------------------------


def plan_safetensors(path: str | Path, arena: Arena, keymap: KeyMap = None) -> int:
    """Plan arena slots from a safetensors header. Returns slot count.

    ``get_tensor`` on an mmap-backed handle exposes shape/dtype without
    faulting in tensor data, so planning costs header bytes only.
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        for src in f.keys():
            if keymap is not None and src not in keymap.values():
                continue  # source key not requested
            name = src if keymap is None else _reverse(keymap)[src]
            t = f.get_tensor(src)
            arena.plan(name, tuple(t.shape), t.dtype)
    return len(arena.names)


def plan_gguf(path: str | Path, arena: Arena, keymap: KeyMap = None) -> int:
    """Plan arena slots from a GGUF header (shapes reversed to torch layout)."""
    with GgufFile(path) as f:
        for info in f.tensors:
            if keymap is not None and info.name not in keymap.values():
                continue
            name = info.name if keymap is None else _reverse(keymap).get(info.name, info.name)
            # GGUF stores ne[0] fastest → torch shape is reversed
            arena.plan(name, tuple(reversed(info.shape)), _GGUF_DTYPES.get(info.type, torch.float32))
    return len(arena.names)


# GGUF type id → torch dtype for passthrough types (quant types dequant to fp32
# on the fly; planned dtype for those is float32 unless the arena says otherwise)
_GGUF_DTYPES = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}


def _reverse(keymap: KeyMap) -> dict[str, str]:
    return {v: k for k, v in (keymap or {}).items()}


# -- loading ---------------------------------------------------------------------


def _into(slot_view: torch.Tensor, data: torch.Tensor, device: torch.device) -> None:
    """Copy one tensor's bytes into its arena slot (single H2D per tensor)."""
    slot_view.copy_(data.to(device=device, non_blocking=True))


def load_safetensors(path: str | Path, arena: Arena, keymap: KeyMap = None,
                     device: str | torch.device = "cpu", drop_cache: bool = True) -> LoadReport:
    """Stream every requested tensor from safetensors into the arena."""
    from safetensors import safe_open

    rep = LoadReport(path=str(path), format="safetensors")
    rep.rss_start_mb = read_rss_mb().get("vmrss", 0)
    t0 = time.time()
    want = set(keymap.values()) if keymap else None
    with safe_open(str(path), framework="pt") as f:
        for src in f.keys():
            if want is not None and src not in want:
                continue
            name = src if keymap is None else _reverse(keymap)[src]
            data = f.get_tensor(src)  # mmap-backed; faults on read, no copy yet
            rep.largest_tensor_mb = max(rep.largest_tensor_mb,
                                        data.numel() * data.element_size() / 2**20)
            _into(arena[name], data, torch.device(device))
            rep.tensors += 1
            rep.bytes += data.numel() * data.element_size()
            del data
    rep.seconds = time.time() - t0
    if drop_cache:
        _fadvise_dontneed(path)
    rep.rss_end_mb = read_rss_mb().get("vmrss", 0)
    return rep


def load_gguf(path: str | Path, arena: Arena, keymap: KeyMap = None,
              device: str | torch.device = "cpu", drop_cache: bool = True) -> LoadReport:
    """Stream every requested tensor from GGUF (dequant → arena slot)."""
    from .io.gguf import dequantize_packed

    rep = LoadReport(path=str(path), format="gguf")
    rep.rss_start_mb = read_rss_mb().get("vmrss", 0)
    t0 = time.time()
    want = set(keymap.values()) if keymap else None
    dev = torch.device(device)
    with GgufFile(path) as f:
        for info in f.tensors:
            if want is not None and info.name not in want:
                continue
            name = info.name if keymap is None else _reverse(keymap)[info.name]
            # read_packed: owned CPU copy of the packed bytes (one tensor at a
            # time — the peak-RAM bound); dequant on device when possible
            packed = f.read_packed(info)
            data = dequantize_packed(packed.to(dev), info.type, info.numel)
            data = data.view(tuple(reversed(info.shape)))
            numel = data.numel()
            del packed
            _into(arena[name], data, dev)
            rep.largest_tensor_mb = max(rep.largest_tensor_mb, numel * data.element_size() / 2**20)
            rep.tensors += 1
            rep.bytes += numel * data.element_size()
            del data
    rep.seconds = time.time() - t0
    if drop_cache:
        _fadvise_dontneed(path)
    rep.rss_end_mb = read_rss_mb().get("vmrss", 0)
    return rep