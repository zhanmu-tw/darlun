"""GGUF weight seeker — safetensors-seeker-compatible lazy access (DESIGN.md §5.1).

Drop-in replacement for :class:`~darlun.engine.io.seekers.SafetensorsSeeker` for
GGUF checkpoints (same ``keys()/__contains__/__len__/get()/get_many()/
cache_stats()/close()`` surface, so the streaming engine consumes either).

Differences from the safetensors seeker (inherent to quantized checkpoints):

- The RAM cache (when ``ram_budget_bytes > 0``) stores the PACKED uint8
  tensors; the budget counts packed bytes, not dequantized size.
- ``get()`` dequantizes on demand: every call returns a fresh tensor (cache
  hits dequantize too; cached packed data is never mutated).
- ``bytes_read`` counts packed bytes pulled from disk.
- Quantized tensors dequantize to float32 (no native checkpoint dtype);
  F16/F32/BF16/... tensors keep their native dtype (zero-copy view of the
  packed bytes — same aliasing semantics as safetensors mmap views).

Discovery mirrors the safetensors seeker: a single ``.gguf`` file, a directory
of ``*.gguf`` files, or an iterable mixing both.  Tensor metadata (GGML type,
logical shape, packed size) is exposed via :meth:`tensor_info` /
:meth:`type_breakdown` for keymap validation.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch

from .gguf import GgufFile, GgufTensorInfo, dequantize_packed, packed_size, type_name
from .seekers import _WARM_MARGIN_BYTES, _available_ram_bytes, prefault_files

logger = logging.getLogger("darlun.engine")


class GgufSeeker:
    """Lazy per-tensor access to GGUF weights with an optional packed-bytes LRU cache."""

    def __init__(self, paths: str | Path | Iterable[str | Path], ram_budget_bytes: int = 0):
        if isinstance(paths, (str, Path)):
            p = Path(paths)
            self._keymap: dict[str, tuple[Path, GgufTensorInfo]] = (
                self._discover(p) if p.is_dir() else self._single_file(p)
            )
        else:
            self._keymap = {}
            for p in paths:
                p = Path(p)
                self._keymap.update(self._discover(p) if p.is_dir() else self._single_file(p))
        self._handles: dict[Path, GgufFile] = {}
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_bytes = 0
        self.ram_budget_bytes = int(ram_budget_bytes)
        # I/O counters: bytes_read counts PACKED bytes read from disk
        self._counters = {"hits": 0, "misses": 0, "bytes_read": 0}

    # -- discovery ---------------------------------------------------------

    @staticmethod
    def _single_file(path: Path) -> dict[str, tuple[Path, GgufTensorInfo]]:
        with GgufFile(path) as f:
            keymap = {t.name: (path, t) for t in f.tensors}
        return keymap

    def _discover(self, directory: Path) -> dict[str, tuple[Path, GgufTensorInfo]]:
        if not directory.is_dir():
            raise FileNotFoundError(f"seeker directory not found: {directory}")
        keymap: dict[str, tuple[Path, GgufTensorInfo]] = {}
        for path in sorted(directory.glob("*.gguf")):
            keymap.update(self._single_file(path))
        if not keymap:
            raise FileNotFoundError(f"no .gguf weights found in {directory}")
        return keymap

    # -- access --------------------------------------------------------------

    def keys(self) -> list[str]:
        return list(self._keymap)

    def __contains__(self, key: str) -> bool:
        return key in self._keymap

    def __len__(self) -> int:
        return len(self._keymap)

    def _handle(self, path: Path) -> GgufFile:
        h = self._handles.get(path)
        if h is None:
            h = GgufFile(path)
            self._handles[path] = h
        return h

    def get(self, key: str, device: str | torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Fetch one tensor and optionally convert device/dtype.

        The RAM cache (when budget > 0) stores the packed bytes; quant types
        are dequantized to float32 on every call, passthrough types are viewed
        in their native dtype.  Conversions happen per-call, so cached packed
        data is never mutated.
        """
        if key not in self._keymap:
            raise KeyError(f"weight not found: {key}")
        path, info = self._keymap[key]
        if key in self._cache:
            packed = self._cache[key]
            self._cache.move_to_end(key)  # LRU touch
            self._counters["hits"] += 1
        else:
            packed = self._handle(path).read_packed(info)
            self._counters["misses"] += 1
            self._counters["bytes_read"] += packed.numel() * packed.element_size()
            if self.ram_budget_bytes > 0:
                self._cache_put(key, packed)
        # Dequantize on the target device: upload the small PACKED bytes and run
        # the dequant there, rather than dequantizing fp32 on CPU and copying
        # the much larger result over the bus (that pegged the CPU).
        dev = torch.device(device) if device is not None else None
        if dev is not None and dev.type == "cuda":
            packed = packed.to(dev)
        tensor = dequantize_packed(packed, info.type, info.numel)
        # GGUF stores ne[0] fastest-varying: the logical PyTorch shape is the
        # reversed dims (matches what SafetensorsSeeker returns natively).
        tensor = tensor.reshape(tuple(reversed(info.shape)))
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        if device is not None:
            dev = torch.device(device)
            if tensor.device != dev:
                tensor = tensor.to(dev)
        return tensor

    def get_many(
        self, keys: Iterable[str], device: str | torch.device | None = None, dtype: torch.dtype | None = None
    ) -> dict[str, torch.Tensor]:
        return {k: self.get(k, device=device, dtype=dtype) for k in keys}

    def warm(self, keys: Iterable[str] | None = None) -> None:
        """Pre-read packed weights into the RAM cache (bounded by budget).

        Moves the one-time disk read from the first denoise step to server
        startup, so every image starts warm. Fills RAM with the PACKED model
        (~7.6 GB for Q8_0), not the dequantized bf16 (which stays on-GPU).
        Does not touch the I/O counters — this is startup pre-load, not
        generation-time streaming. No-op when the budget is 0.

        ``keys`` restricts warming to a subset (all keys when omitted).
        """
        if self.ram_budget_bytes <= 0:
            return
        # co-tenant-aware: packed bytes cloned into owned RAM that don't fit get
        # swapped, which reads back slower than the mmap'd file. Warm only when
        # there's clearly room.
        avail = _available_ram_bytes()
        if avail and self.ram_budget_bytes > avail - _WARM_MARGIN_BYTES:
            logger.warning(
                "gguf seeker: skipping RAM warm — budget %.1f GB exceeds available RAM "
                "(%.1f GB after a %.1f GB margin); weights will stream from disk",
                self.ram_budget_bytes / 1e9, avail / 1e9, _WARM_MARGIN_BYTES / 1e9,
            )
            return
        target = self._keymap if keys is None else {k: self._keymap[k] for k in keys if k in self._keymap}
        for key, (path, info) in target.items():
            if key in self._cache:
                continue
            packed = self._handle(path).read_packed(info)
            self._cache_put(key, packed)

    def _cache_put(self, key: str, tensor: torch.Tensor) -> None:
        self._cache[key] = tensor
        self._cache_bytes += tensor.numel() * tensor.element_size()
        while self.ram_budget_bytes > 0 and self._cache_bytes > self.ram_budget_bytes and self._cache:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= evicted.numel() * evicted.element_size()

    # -- metadata (keymap validation) ------------------------------------------

    def tensor_info(self, key: str) -> dict:
        """Metadata for one key: GGML type, logical shape, packed size, file."""
        if key not in self._keymap:
            raise KeyError(f"weight not found: {key}")
        path, info = self._keymap[key]
        return {
            "name": info.name,
            "type": info.type,
            "type_name": type_name(info.type),
            "shape": info.shape,
            "numel": info.numel,
            "packed_bytes": packed_size(info.type, info.numel),
            "file": str(path),
        }

    def type_breakdown(self) -> dict[str, int]:
        """Tensor count per GGML type name across the whole keymap."""
        breakdown: dict[str, int] = {}
        for _path, info in self._keymap.values():
            name = type_name(info.type)
            breakdown[name] = breakdown.get(name, 0) + 1
        return dict(sorted(breakdown.items(), key=lambda kv: -kv[1]))

    def file_metadata(self) -> dict[str, dict]:
        """Parsed KV metadata per file (general.name, tokenizer, ...)."""
        out: dict[str, dict] = {}
        for path in {p for p, _ in self._keymap.values()}:
            out[str(path)] = dict(self._handle(path).metadata)
        return out

    # -- lifecycle ---------------------------------------------------------------

    def cache_stats(self) -> dict:
        return {
            "entries": len(self._cache),
            "bytes": self._cache_bytes,
            "budget": self.ram_budget_bytes,
            **self._counters,
        }

    def clear_cache(self) -> None:
        """Drop the packed RAM cache (free the bytes); keymap and file handles
        stay open so weights can still be re-read on demand."""
        self._cache.clear()
        self._cache_bytes = 0

    def data_files(self) -> list[Path]:
        """Backing GGUF files this seeker reads from."""
        return sorted({path for path, _info in self._keymap.values()})

    def prefault(self, *, headroom_bytes: int = _WARM_MARGIN_BYTES) -> int:
        """Read backing GGUFs into the OS page cache (reclaimable, co-tenant
        safe) so the first generation reads from RAM. Returns bytes warmed."""
        return prefault_files(self.data_files(), headroom_bytes=headroom_bytes)

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.close()
            except Exception:  # pragma: no cover - best effort
                pass
        self._handles.clear()
        self._cache.clear()
        self._cache_bytes = 0