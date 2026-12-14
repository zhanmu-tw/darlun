"""VRAM arena — one reservation, aligned slots, view aliasing."""

import pytest

torch = pytest.importorskip("torch")

from darlun.engine.arena import ALIGN, Arena


def test_plan_offsets_and_sizes_aligned():
    a = Arena("cpu")
    s1 = a.plan("w1", (64, 128), torch.float16)
    s2 = a.plan("w2", (7,), torch.float32)
    assert s1.nbytes == 64 * 128 * 2
    assert s1.offset == 0
    assert s2.offset % ALIGN == 0
    assert s2.offset >= s1.offset + s1.nbytes
    assert s2.nbytes == ALIGN  # 28 bytes padded to alignment
    assert a.planned_bytes == s2.offset + s2.nbytes


def test_duplicate_plan_raises():
    a = Arena("cpu")
    a.plan("w", (4,), torch.float32)
    with pytest.raises(KeyError):
        a.plan("w", (4,), torch.float32)


def test_allocate_is_one_buffer():
    a = Arena("cpu")
    a.plan("w1", (64, 128), torch.float16)
    a.plan("w2", (256,), torch.float32)
    total = a.allocate()
    assert total == a.planned_bytes
    assert a._flat is not None
    assert a._flat.numel() == total
    assert a._flat.dtype == torch.uint8
    # idempotent
    assert a.allocate() == total


def test_getitem_before_allocate_raises():
    a = Arena("cpu")
    a.plan("w", (4,), torch.float32)
    with pytest.raises(AssertionError):
        _ = a["w"]


def test_views_are_stable_and_alias_the_buffer():
    a = Arena("cpu")
    a.plan("w", (4, 8), torch.float32)
    a.allocate()
    v1 = a["w"]
    v2 = a["w"]
    assert v1 is v2  # cached view
    assert v1.shape == (4, 8) and v1.dtype == torch.float32
    # writes through the view land in the flat buffer (aliasing, not copy)
    v1.fill_(3.5)
    raw = a._flat[a.slot("w").offset: a.slot("w").offset + v1.numel() * 4]
    assert torch.all(raw.view(torch.float32) == 3.5)
    # distinct slots don't overlap
    a.plan("z", (4, 8), torch.float32)
    a2 = Arena("cpu")
    a2.plan("w", (4, 8), torch.float32)
    a2.plan("z", (4, 8), torch.float32)
    a2.allocate()
    a2["w"].fill_(1.0)
    a2["z"].fill_(2.0)
    assert torch.all(a2["w"] == 1.0) and torch.all(a2["z"] == 2.0)


def test_copy_into_view_roundtrips_values():
    a = Arena("cpu")
    a.plan("w", (3, 5), torch.float16)
    a.allocate()
    src = torch.arange(15, dtype=torch.float16).reshape(3, 5)
    a["w"].copy_(src)
    torch.testing.assert_close(a["w"], src)


def test_padding_trimmed_in_view():
    a = Arena("cpu")
    a.plan("tiny", (3,), torch.float32)  # 12 bytes, padded to ALIGN
    a.allocate()
    assert a["tiny"].numel() == 3
    assert a.slot("tiny").nbytes == ALIGN


def test_stats_and_free():
    a = Arena("cpu")
    a.plan("w", (8,), torch.float32)
    a.allocate()
    st = a.stats()
    assert st["allocated"] and st["slots"] == 1 and st["device"] == "cpu"
    a.free()
    assert a.stats()["allocated"] is False
    assert "w" not in a