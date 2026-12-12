"""Weight seekers — lazy per-tensor reads from safetensors shards (DESIGN.md §5.1).

M1 scope: disk (mmap via the safetensors lib) with an optional LRU RAM cache
bounded by ``ram_budget_bytes``. GGUF seeking + dequant lands with M3.

Shard discovery (directory mode):
- any ``*index.json`` containing ``weight_map`` → key→shard map (diffusers
  ``diffusion_pytorch_model.safetensors.index.json`` and transformers
  ``model.safetensors.index.json`` layouts)
- else every ``*.safetensors`` file, headers scanned for key discovery
  (single-file layout, e.g. the official VAE)
"""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open

logger = logging.getLogger("darlun.engine")

# Leave this much RAM free when deciding whether to warm a model into owned
# (anonymous) RAM. Owned RAM that does not fit gets swapped out, and reading it
# back from swap is SLOWER than streaming the mmap'd file off NVMe — so warm
# only when the clone, plus torch.compile/OS/python overhead, clearly fits.
_WARM_MARGIN_BYTES = 6 * 2**30  # 6 GiB


def _available_ram_bytes() -> int:
    """Available system RAM (MemAvailable) in bytes; 0 when unknown (treated as
    "no limit" by callers)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def prefault_files(paths: Iterable[Path], *, headroom_bytes: int = _WARM_MARGIN_BYTES) -> int:
    """Read the given files into the OS **page cache** so later mmap reads hit
    RAM instead of NVMe.

    Unlike :meth:`SafetensorsSeeker.warm` (which clones weights into *owned*
    anonymous RAM that the kernel can only reclaim by swapping), this leaves the
    bytes as **reclaimable page-cache pages**: a co-tenant that needs RAM (e.g.
    an LLM on the same box) can take them straight back without any swap, so a
    pre-warm can never push the neighbour toward swap/OOM. The pages simply fall
    back to streaming from disk if they are reclaimed — i.e. it degrades to the
    cold behaviour, never worse.

    Only faults the files when free RAM (MemAvailable) clearly covers them plus
    ``headroom_bytes``; otherwise it is a no-op (stream on demand). Returns the
    number of bytes requested for readahead.
    """
    files = []
    total = 0
    for p in paths:
        try:
            total += p.stat().st_size
            files.append(p)
        except OSError:
            continue
    avail = _available_ram_bytes()
    if avail and total > avail - headroom_bytes:
        logger.warning(
            "prefault: skipping page-cache pre-warm — %.1f GB of weights exceed "
            "available RAM (%.1f GB after a %.1f GB headroom); will stream from disk",
            total / 1e9, (avail - headroom_bytes) / 1e9, headroom_bytes / 1e9,
        )
        return 0
    read = 0
    for p in files:
        try:
            with open(p, "rb") as fh:
                # ask the kernel for readahead, then touch every page so the
                # populate completes before the first generation starts
                try:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
                except (OSError, AttributeError):
                    pass
                while chunk := fh.read(32 << 20):
                    read += len(chunk)
        except OSError:
            continue
    if read:
        logger.info("prefault: pre-warmed %.1f GB into the page cache", read / 1e9)
    return read


class SafetensorsSeeker:
    """Lazy per-tensor access to safetensors weights with optional RAM cache."""

    def __init__(self, paths: str | Path | Iterable[str | Path], ram_budget_bytes: int = 0):
        if isinstance(paths, (str, Path)):
            self._keymap = self._discover(Path(paths))
        else:
            self._keymap = {}
            for p in paths:
                self._keymap.update(self._discover(Path(p)) if Path(p).is_dir() else self._single_file(Path(p)))
        self._handles: dict[Path, object] = {}
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cache_bytes = 0
        self.ram_budget_bytes = int(ram_budget_bytes)
        # I/O counters (M1 reporting: disk reads vs RAM-cache hits)
        self._counters = {"hits": 0, "misses": 0, "bytes_read": 0}

    # -- discovery ---------------------------------------------------------

    @staticmethod
    def _single_file(path: Path) -> dict[str, Path]:
        keymap: dict[str, Path] = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                keymap[k] = path
        return keymap

    def _discover(self, directory: Path) -> dict[str, Path]:
        if not directory.is_dir():
            raise FileNotFoundError(f"seeker directory not found: {directory}")
        index_files = sorted(directory.glob("*index.json"))
        for idx_path in index_files:
            try:
                with open(idx_path) as fh:
                    weight_map = json.load(fh).get("weight_map")
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(weight_map, dict):
                continue
            keymap = {}
            for key, shard in weight_map.items():
                shard_path = directory / shard
                if shard_path.exists():
                    keymap[key] = shard_path
                else:
                    logger.warning("index shard missing: %s", shard_path)
            if keymap:
                logger.debug("seeker: %d keys via index %s", len(keymap), idx_path.name)
                return keymap
        # no index: scan every safetensors file's header
        return self._single_file_scan(directory)

    def _single_file_scan(self, directory: Path) -> dict[str, Path]:
        keymap: dict[str, Path] = {}
        for path in sorted(directory.glob("*.safetensors")):
            keymap.update(self._single_file(path))
        if not keymap:
            raise FileNotFoundError(f"no safetensors weights found in {directory}")
        return keymap

    # -- access --------------------------------------------------------------

    def keys(self) -> list[str]:
        return list(self._keymap)

    def __contains__(self, key: str) -> bool:
        return key in self._keymap

    def __len__(self) -> int:
        return len(self._keymap)

    def _handle(self, path: Path):
        h = self._handles.get(path)
        if h is None:
            h = safe_open(path, framework="pt")
            self._handles[path] = h
        return h

    def get(self, key: str, device: str | torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Fetch one tensor (checkpoint dtype) and optionally convert device/dtype.

        RAM cache (when budget > 0) stores the checkpoint-dtype CPU tensor;
        conversions happen per-call so cached tensors are never mutated.
        """
        if key not in self._keymap:
            raise KeyError(f"weight not found: {key}")
        if key in self._cache:
            tensor = self._cache[key]
            self._cache.move_to_end(key)  # LRU touch
            self._counters["hits"] += 1
        else:
            tensor = self._handle(self._keymap[key]).get_tensor(key)
            self._counters["misses"] += 1
            self._counters["bytes_read"] += tensor.numel() * tensor.element_size()
            if self.ram_budget_bytes > 0:
                self._cache_put(key, tensor)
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
        """Pre-read weights into owned RAM, so generation never faults file
        pages in from disk.

        The mmap'd safetensors view returned by ``get()`` is file-backed and
        evictable: under RAM pressure the OS drops it and the next access
        re-reads from NVMe. ``warm()`` clones each tensor into anonymous RAM
        (immune to page-cache eviction), bounded by ``ram_budget_bytes``. A
        budget of 0 leaves warming to the OS page cache.

        ``keys`` restricts warming to a subset (e.g. the remapped keys a
        consumer actually uses, skipping a skipped visual tower / lm_head).
        """
        if self.ram_budget_bytes <= 0:
            return
        # co-tenant-aware: owned RAM only helps if it stays resident. If the
        # clone can't fit in available RAM it would swap out and every read
        # would fault from disk — worse than streaming the mmap'd file. Warm
        # only when there's clearly room (budget caps the clone size).
        avail = _available_ram_bytes()
        if avail and self.ram_budget_bytes > avail - _WARM_MARGIN_BYTES:
            logger.warning(
                "seeker: skipping RAM warm — budget %.1f GB exceeds available RAM "
                "(%.1f GB after a %.1f GB margin); weights will stream from disk",
                self.ram_budget_bytes / 1e9, avail / 1e9, _WARM_MARGIN_BYTES / 1e9,
            )
            return
        target = self._keymap if keys is None else {k: self._keymap[k] for k in keys if k in self._keymap}
        for key, path in target.items():
            if key in self._cache:
                continue
            # clone() forces the bytes out of the mmap into owned RAM
            tensor = self._handle(path).get_tensor(key).clone()
            self._cache_put(key, tensor)

    def clear_cache(self) -> None:
        """Drop the RAM cache (free the bytes); keymap and file handles stay
        open so weights can still be re-read on demand."""
        self._cache.clear()
        self._cache_bytes = 0

    def data_files(self) -> list[Path]:
        """Backing weight files this seeker reads from."""
        return sorted(set(self._keymap.values()))

    def prefault(self, *, headroom_bytes: int = _WARM_MARGIN_BYTES) -> int:
        """Read backing files into the OS page cache (reclaimable, co-tenant
        safe) so the first generation reads from RAM. Returns bytes warmed."""
        return prefault_files(self.data_files(), headroom_bytes=headroom_bytes)

    def _cache_put(self, key: str, tensor: torch.Tensor) -> None:
        self._cache[key] = tensor
        self._cache_bytes += tensor.numel() * tensor.element_size()
        while self.ram_budget_bytes > 0 and self._cache_bytes > self.ram_budget_bytes and self._cache:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= evicted.numel() * evicted.element_size()

    def cache_stats(self) -> dict:
        return {
            "entries": len(self._cache),
            "bytes": self._cache_bytes,
            "budget": self.ram_budget_bytes,
            **self._counters,
        }

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.close()
            except Exception:  # pragma: no cover - best effort
                pass
        self._handles.clear()
        self._cache.clear()
        self._cache_bytes = 0


class RemappedSeeker:
    """View that translates our parameter names -> checkpoint keys.

    Used for checkpoints whose layout differs from our module naming
    (e.g. transformers' ``model.``-prefixed Qwen2.5-VL text encoder).
    """

    def __init__(self, inner: SafetensorsSeeker, remap: dict[str, str]):
        """remap: our_key -> checkpoint_key."""
        self._inner = inner
        self._remap = remap
        self._reverse = {v: k for k, v in remap.items()}

    def keys(self) -> list[str]:
        return list(self._remap)

    def __contains__(self, key: str) -> bool:
        return key in self._remap

    def __len__(self) -> int:
        return len(self._remap)

    def get(self, key: str, device=None, dtype=None) -> torch.Tensor:
        return self._inner.get(self._remap[key], device=device, dtype=dtype)

    def get_many(self, keys, device=None, dtype=None):
        return {k: self.get(k, device=device, dtype=dtype) for k in keys}

    def cache_stats(self):
        return self._inner.cache_stats()

    def warm(self, keys=None):
        inner = getattr(self, "_inner", None)
        if inner is None or not hasattr(inner, "warm"):
            return
        # warm only the checkpoint keys we actually use (skip a skipped
        # visual tower / lm_head), not the whole underlying keymap
        inner.warm(list(self._remap.values()) if keys is None else keys)

    def clear_cache(self):
        if hasattr(self._inner, "clear_cache"):
            self._inner.clear_cache()

    def data_files(self):
        return self._inner.data_files() if hasattr(self._inner, "data_files") else []

    def prefault(self, *, headroom_bytes: int = _WARM_MARGIN_BYTES) -> int:
        inner = getattr(self, "_inner", None)
        if inner is None or not hasattr(inner, "prefault"):
            return 0
        return inner.prefault(headroom_bytes=headroom_bytes)

    def close(self):
        self._inner.close()