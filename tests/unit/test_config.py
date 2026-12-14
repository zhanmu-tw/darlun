"""Boundary config — DARLUN_STEPS default resolution."""

from darlun.engine.config import MAX_STEPS, default_steps


def test_default_steps_is_8(monkeypatch):
    monkeypatch.delenv("DARLUN_STEPS", raising=False)
    assert default_steps() == 8


def test_env_override(monkeypatch):
    monkeypatch.setenv("DARLUN_STEPS", "4")
    assert default_steps() == 4


def test_garbage_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("DARLUN_STEPS", "not-a-number")
    assert default_steps() == 8


def test_max_steps_constant():
    assert MAX_STEPS == 8
