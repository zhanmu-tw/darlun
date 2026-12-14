"""Prompt-embedding cache — VRAM-resident, byte-budgeted LRU (spec §7.5).

SHA256(prompt + seed-affecting encode params) → cached T5/CLIP embeddings.
Repeat prompts, edits, and img2img variants skip text encoding entirely.

Budget is in **bytes, not entries**: a 1024-token T5 embedding is ~8MB at
fp16, so an entry-count cap would either waste VRAM or blow the budget
depending on prompt length. Default cap 256MB ≈ 30 long-prompt entries.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from typing import Iterable

import torch

DEFAULT_MAX_BYTES = 256 * 2**20


def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class EmbeddingCache:
    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES, device: str | torch.device = "cpu"):
        self.max_bytes = max_bytes
        self.device = torch.device(device)
        self._store: OrderedDict[str, tuple[torch.Tensor, ...]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # -- keys ----------------------------------------------------------------

    @staticmethod
    def key(prompt: str, **encode_params) -> str:
        """Content hash of everything that changes the embedding.

        Seed does NOT belong here (it affects sampling, not encoding) — but
        any tokenizer/model/param change must be passed so the key changes.
        """
        payload = json.dumps({"prompt": prompt, "params": encode_params},
                             sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # -- operations ----------------------------------------------------------

    @staticmethod
    def _size(tensors: Iterable[torch.Tensor]) -> int:
        return sum(_tensor_bytes(t) for t in tensors)

    def get(self, key: str) -> tuple[torch.Tensor, ...] | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)  # LRU touch
        self.hits += 1
        return entry

    def put(self, key: str, tensors: tuple[torch.Tensor, ...] | list[torch.Tensor]) -> None:
        tensors = tuple(t.to(self.device) if t.device != self.device else t for t in tensors)
        size = self._size(tensors)
        if size > self.max_bytes:
            raise ValueError(f"single embedding {size / 2**20:.0f}MB exceeds cache budget "
                             f"{self.max_bytes / 2**20:.0f}MB — raise max_bytes or trim sequence")
        self._store[key] = tensors
        self._store.move_to_end(key)
        self._bytes += size
        while self._bytes > self.max_bytes and len(self._store) > 1:
            _, old = self._store.popitem(last=False)
            self._bytes -= self._size(old)
            self.evictions += 1

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def clear(self) -> None:
        self._store.clear()
        self._bytes = 0

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "entries": len(self._store),
            "bytes": self._bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": round(self.hits / total, 3) if total else None,
        }