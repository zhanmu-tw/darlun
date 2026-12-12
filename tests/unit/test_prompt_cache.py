"""Unit test: prompt-embedding cache (DESIGN.md §9.5).

The cache is a bounded LRU; correctness is simple, but the eviction/LRU-touch
behaviour and the bit-exactness of the pipeline integration are the parts worth
pinning.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.prompt_cache import PromptEmbedCache  # noqa: E402


def test_lru_eviction():
    c = PromptEmbedCache(max_entries=3)
    c.put("a", 1)
    c.put("b", 2)
    c.put("c", 3)
    assert len(c) == 3

    c.put("d", 4)  # evicts "a" (least recently used)
    assert c.get("a") is None
    assert c.get("b") == 2 and c.get("c") == 3 and c.get("d") == 4


def test_lru_touch_on_get():
    c = PromptEmbedCache(max_entries=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")  # touch "a" -> "b" is now least recently used
    c.put("c", 3)
    assert c.get("a") == 1
    assert c.get("b") is None  # evicted


def test_miss_returns_none():
    c = PromptEmbedCache()
    assert c.get("nope") is None


def test_clear():
    c = PromptEmbedCache()
    c.put("a", 1)
    c.clear()
    assert len(c) == 0 and c.get("a") is None


def test_tensor_value_is_reused_identity():
    """A hit returns the exact stored object (the pipeline re-moves it)."""
    c = PromptEmbedCache()
    t = torch.randn(2, 3)
    c.put("p", t)
    assert c.get("p") is t
