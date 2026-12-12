"""Prompt-embedding cache (DESIGN.md §9.5 — conditioning caching).

The text encoder is the I/O-bound part of every generation (Qwen-Image-2.1
streams ~17.5 GB off NVMe per *unique* prompt; FLUX.3 streams its 8 GB Qwen3-VL
tower). For the common workflow — iterating on the same prompt with different
seeds / sizes / steps / guidance — the prompt conditioning is identical every
run, so caching it (keyed by the prompt string) turns a 3–8.5s encode into a
~0s RAM lookup.

This module is only the bounded LRU; each pipeline owns its own instance and
decides what to store (typically a tuple of tensors on CPU) and how to move it
back on a hit. The embeddings are deterministic for a given (prompt, model), so
a cache hit is bit-identical to a fresh encode — a pure win, never an
approximation.
"""

from __future__ import annotations

from collections import OrderedDict


class PromptEmbedCache:
    """Bounded LRU cache mapping a prompt string to its encoded conditioning.

    Values are arbitrary (a tuple of tensors, stored on CPU by the caller). Not
    thread-safe by design: the server runs one generation at a time on a single
    worker thread (``server/jobs.py``).
    """

    def __init__(self, max_entries: int = 128):
        self.max_entries = max_entries
        self._cache: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        """Return the cached entry for ``key``, or ``None`` on a miss."""
        entry = self._cache.get(key)
        if entry is None:
            return None
        self._cache.move_to_end(key)  # LRU touch
        return entry

    def put(self, key: str, value) -> None:
        """Store ``value`` under ``key``, evicting the least-recently-used entry
        once the cache exceeds ``max_entries``."""
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
