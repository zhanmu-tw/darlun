"""Unit tests for the profiling / free-GPU detection helpers (Phase 0).

The nvidia-smi parsers are pure — they take canned text, so no GPU is needed.
"""

from __future__ import annotations

import time

import pytest

from darlun.engine.runtime.profiling import (
    GPUStatus,
    PhaseTimer,
    _parse_gpu_rows,
    _parse_proc_rows,
    _parse_uuid_rows,
    co_tenant,
    freest_gpu,
)


def test_scan_gpus_excludes_self_pid(monkeypatch):
    """scan_gpus() drops the caller's own process, but keeps a real co-tenant."""
    from darlun.engine.runtime import profiling

    def fake_run(cmd):
        joined = " ".join(cmd)
        if "query-gpu=index,name" in joined:
            return "0, NVIDIA GeForce RTX 3090, 24576, 4200, 93\n"
        if "index,uuid" in joined:
            return "0, GPU-aaaa\n"
        if "query-compute-apps" in joined:
            return (
                "GPU-aaaa, 999, 20480, /opt/darlun/.venv/bin/python\n"
                "GPU-aaaa, 4321, 16384, /opt/strata/terminal/engine/strata\n"
            )
        return None

    monkeypatch.setattr(profiling, "_run", fake_run)
    gpus = profiling.scan_gpus(self_pid=999)  # Darlun's own pid
    assert len(gpus) == 1
    assert [p["pid"] for p in gpus[0].processes] == [4321]  # only strata remains
    assert gpus[0].busy  # genuine co-tenant still flagged


def test_parse_gpu_rows():
    text = (
        "0, NVIDIA GeForce RTX 3090, 24576, 4200, 93\n"
        "1, NVIDIA GeForce RTX 3090, 24576, 20000, 3\n"
    )
    rows = _parse_gpu_rows(text)
    assert len(rows) == 2
    assert rows[0]["index"] == 0
    assert rows[0]["total_gb"] == 24.0
    assert rows[0]["free_gb"] == pytest.approx(4.10, abs=0.02)
    assert rows[0]["util_pct"] == 93.0
    assert rows[1]["free_gb"] == pytest.approx(19.53, abs=0.02)


def test_parse_uuid_rows():
    rows = _parse_uuid_rows("0, GPU-aaaa\n1, GPU-bbbb\n")
    assert rows == {0: "GPU-aaaa", 1: "GPU-bbbb"}


def test_parse_proc_rows():
    text = (
        "GPU-aaaa, 1234, 4096, /usr/bin/python3\n"
        "GPU-bbbb, 999, 512, /usr/bin/python3\n"
    )
    rows = _parse_proc_rows(text)
    assert len(rows) == 2
    assert rows[0]["gpu_uuid"] == "GPU-aaaa"
    assert rows[0]["pid"] == 1234
    assert rows[0]["mem_gb"] == 4.0


def test_busy_threshold():
    idle = GPUStatus(0, "x", 24.0, 23.0, 2.0, processes=[{"pid": 1, "mem_gb": 0.3, "name": "python"}])
    assert idle.clean and not idle.busy
    busy = GPUStatus(1, "x", 24.0, 8.0, 95.0, processes=[{"pid": 2, "mem_gb": 16.0, "name": "python"}])
    assert busy.busy and not busy.clean


def test_freest_gpu_and_co_tenant():
    a = GPUStatus(0, "a", 24.0, 5.0, 90.0, processes=[{"pid": 1, "mem_gb": 19.0, "name": "x"}])
    b = GPUStatus(1, "b", 24.0, 22.0, 2.0)
    assert freest_gpu([a, b]) is b
    assert co_tenant(a) == [{"pid": 1, "mem_gb": 19.0, "name": "x"}]
    assert co_tenant(b) == []


def test_freest_gpu_empty():
    assert freest_gpu([]) is None


def test_phase_timer_buckets_phases():
    t = PhaseTimer()
    # encode 0.1s, denoise (3 steps) 0.3s, decode 0.05s
    t("encoding", 0, 1)
    time.sleep(0.1)
    t("denoising", 0, 3)
    time.sleep(0.1)
    t("denoising", 1, 3)
    time.sleep(0.1)
    t("denoising", 2, 3)
    time.sleep(0.1)
    t("decoding", 1, 1)
    time.sleep(0.05)
    phases = t.finish()
    assert set(phases) == {"encoding", "denoising", "decoding"}
    assert phases["denoising"] > phases["encoding"]
    assert phases["encoding"] > 0.05
    # decode is the shortest
    assert phases["decoding"] < phases["denoising"]


def test_phase_timer_finish_idempotent():
    t = PhaseTimer()
    t("encoding", 0, 1)
    first = t.finish()
    second = t.finish()
    assert first == second  # no double-count after finish
