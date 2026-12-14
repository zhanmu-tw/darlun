"""Prompt-embedding cache — byte-budgeted VRAM LRU (spec §7.5)."""

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.cache import EmbeddingCache


def test_key_deterministic():
    k1 = EmbeddingCache.key("a purple cat", model="flux", seq=512)
    k2 = EmbeddingCache.key("a purple cat", model="flux", seq=512)
    assert k1 == k2
    assert len(k1) == 64  # sha256 hex


def test_key_sensitive_to_every_encode_param():
    base = EmbeddingCache.key("cat")
    assert EmbeddingCache.key("cat", model="flux") != base
    assert EmbeddingCache.key("CAT") != base
    assert EmbeddingCache.key("cat ", ) != base


def test_put_get_and_hit_miss_stats():
    c = EmbeddingCache(max_bytes=1 << 20)
    emb = (torch.randn(1, 77, 16),)
    k = c.key("hello")
    assert c.get(k) is None            # miss
    c.put(k, emb)
    got = c.get(k)
    assert got is not None
    assert torch.equal(got[0], emb[0])
    st = c.stats()
    assert st["hits"] == 1 and st["misses"] == 1 and st["hit_rate"] == 0.5


def test_lru_eviction_by_bytes_not_entries():
    # 1KB entries, budget 2.5KB → at most 2 resident
    c = EmbeddingCache(max_bytes=2500)
    for i in range(3):
        c.put(c.key(f"p{i}"), (torch.zeros(256, dtype=torch.float32),))  # 1KB each
    assert c.stats()["entries"] == 2
    assert c.stats()["evictions"] == 1
    assert c.stats()["bytes"] <= 2500
    # oldest evicted, newest resident
    assert c.key("p0") not in c
    assert c.key("p2") in c


def test_get_refreshes_lru_position():
    c = EmbeddingCache(max_bytes=2500)
    for i in range(2):
        c.put(c.key(f"p{i}"), (torch.zeros(256),))
    c.get(c.key("p0"))          # touch p0 → p1 becomes LRU
    c.put(c.key("p2"), (torch.zeros(256),))
    assert c.key("p1") not in c
    assert c.key("p0") in c and c.key("p2") in c


def test_oversize_single_embedding_raises():
    c = EmbeddingCache(max_bytes=1000)
    with pytest.raises(ValueError, match="exceeds cache budget"):
        c.put(c.key("huge"), (torch.zeros(1024),))  # 4KB > 1KB


def test_clear():
    c = EmbeddingCache()
    c.put(c.key("x"), (torch.zeros(8),))
    c.clear()
    assert c.stats()["entries"] == 0 and c.stats()["bytes"] == 0