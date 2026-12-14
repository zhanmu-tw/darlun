"""Host-RAM watchdog — spec §2: "zero tolerance for system RAM".

The host runs an LLM co-tenant with most RAM committed; growth from this
engine risks an OOM kill of it. That makes host residency a *correctness
property*: we assert memory continuously and abort on violation.

Budget (operator decision 2026-12-14; revised after containerizing surfaced
the VmRSS pitfall — see FLASH-PLAN.md §11):
  - RssAnon ≤ 2048 MB  HARD — violation aborts the process.
  - RssAnon ≤ 1600 MB  SOFT — warn early, before the hard ceiling.
  - VmRSS — INFORMATIONAL only (reported in /health + metrics, never aborts).
  - zero-growth-after-warmup is the load-bearing guarantee (asserted in
    tests/gpu/test_sdxl_e2e.py): steady RssAnon must be flat across gens.

Why the hard abort keys on RssAnon and not VmRSS: VmRSS = anon + file-backed
pages (RssFile/RssShmem). The file-backed part is kernel-reclaimable
page-cache — the ~5GB safetensors weight mmap during load, ~600MB of
torch/CUDA library mappings at steady. It is counted in VmRSS but pressures
nobody: the kernel hands it back instantly under memory pressure. RssAnon is
the *unreclaimable* heap — the only memory that truly competes with the
co-tenant and can OOM-kill it. Aborting on VmRSS killed a healthy engine on
cache it can always give back (the container restart loop this revision
fixes: load-phase VmRSS hit 5.7GB while RssAnon was 436MB).

Why not the original ≤1GB target: unreachable with the hybrid
torch+diffusers+transformers runtime. Measured on owl (torch 2.14.1+cu126),
the unreclaimable (RssAnon) footprint is ~436MB during load and ~1.45GB
after the first generation (one-time cuBLAS/cuDNN warmup), then FLAT
(gen2 == gen1). The 2048MB RssAnon ceiling gives headroom over that floor;
zero-growth is what actually protects the LLM co-tenant from OOM.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Callable

DEFAULT_LIMIT_MB = 2048
DEFAULT_SOFT_MB = 1600
DEFAULT_LOAD_LIMIT_MB = 2048   # spec §2: transient during weight load
DEFAULT_INTERVAL_S = 2.0

_KEYS = ("VmRSS", "RssAnon", "RssFile", "RssShmem")


def read_rss_mb(proc_status: str = "/proc/self/status") -> dict[str, int]:
    """Sample /proc/self/status → {vmrss, rssanon, rssfile, rssshmem} in MB."""
    out: dict[str, int] = {}
    with open(proc_status) as fh:
        for line in fh:
            key = line.split(":", 1)[0]
            if key in _KEYS:
                out[key.lower()] = int(line.split()[1]) // 1024
    return out


class RSSWatchdog:
    """Daemon-thread RSS monitor.

    ``on_violation`` — called (in the watchdog thread) when RssAnon exceeds
    the ceiling (``load_limit_mb`` while loading, else ``limit_mb``); default
    ``os.abort`` (spec: "process aborts if exceeded"). RssAnon, not VmRSS —
    see the module docstring for why file-backed pages must not trip it.
    ``on_soft``      — called when RssAnon exceeds ``soft_mb`` (warn).
    ``metrics``      — optional Metrics; violations are emitted as JSONL.
    ``reader``       — injection point for tests (default /proc reader).
    """

    def __init__(
        self,
        limit_mb: int = DEFAULT_LIMIT_MB,
        soft_mb: int = DEFAULT_SOFT_MB,
        interval_s: float = DEFAULT_INTERVAL_S,
        on_violation: Callable[[], None] | None = None,
        on_soft: Callable[[dict], None] | None = None,
        metrics=None,
        reader: Callable[[], dict[str, int]] = read_rss_mb,
        load_limit_mb: int = DEFAULT_LOAD_LIMIT_MB,
    ):
        self.limit_mb = limit_mb
        self.soft_mb = soft_mb
        self.interval_s = interval_s
        self.on_violation = on_violation or os.abort
        self.on_soft = on_soft
        self.metrics = metrics
        self._reader = reader
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last: dict[str, int] = {}
        self.violations: list[dict] = []
        self._soft_warned = False
        # Load phase: spec §2 allows ≤2GB transient while weights stream in;
        # the steady ceiling (limit_mb) applies once generation starts.
        self.load_limit_mb = load_limit_mb
        self.phase = "steady"

    def set_phase(self, phase: str) -> None:
        """'loading' relaxes the hard ceiling to load_limit_mb (transient);
        'steady' (default) enforces limit_mb."""
        assert phase in ("loading", "steady"), phase
        self.phase = phase

    # -- checking ----------------------------------------------------------

    def check(self) -> dict | None:
        """One sample + threshold evaluation. Returns a violation record or None.

        Hard abort keys on RssAnon (unreclaimable heap = the co-tenant threat);
        VmRSS is recorded for context but never triggers (see module docstring).
        """
        self.last = self._reader()
        rss = self.last.get("vmrss", 0)
        anon = self.last.get("rssanon", 0)
        limit = self.load_limit_mb if self.phase == "loading" else self.limit_mb
        if anon > limit:
            rec = {"kind": "hard", "metric": "rssanon", "rssanon_mb": anon,
                   "vmrss_mb": rss, "limit_mb": limit, "phase": self.phase,
                   "ts": round(time.time(), 3)}
            self.violations.append(rec)
            if self.metrics:
                self.metrics.event("rss_violation", **rec)
            self.on_violation()
            return rec
        if self.phase == "steady" and anon > self.soft_mb and not self._soft_warned:
            self._soft_warned = True
            rec = {"kind": "soft", "vmrss_mb": rss, "rssanon_mb": anon,
                   "soft_mb": self.soft_mb, "ts": round(time.time(), 3)}
            self.violations.append(rec)
            if self.metrics:
                self.metrics.event("rss_soft_warning", **rec)
            if self.on_soft:
                self.on_soft(rec)
            return rec
        return None

    # -- lifecycle ---------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.check()
            except Exception:  # noqa: BLE001 — watchdog must never die silently
                # A failed /proc read is not a reason to kill the engine;
                # surface it and keep sampling.
                if self.metrics:
                    self.metrics.event("watchdog_error")

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="rss-watchdog", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None