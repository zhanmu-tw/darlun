"""Benchmarking & profiling support (perf plan, Phase 0).

Two things the perf work needs before any kernel change ships:

1. **Honest-by-construction GPU selection** — pick the freest card and flag
   timings contaminated by a co-tenant (a shared box where another model moves
   between GPUs, e.g. strata). A benchmark run on a card that also hosts a
   foreign process both distorts the wall-clock *and* trips the streaming /
   OOM-fallback path, so it measures the wrong configuration.
2. **Phase-level timing** — encode / denoise / decode split, so we stop
   guessing where the time goes.

All ``nvidia-smi`` parsing is pure (``_parse_*`` functions take canned text),
so the logic is tested without a GPU; :func:`scan_gpus` is the only function
that shells out.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass, field

# A card is "busy" if a foreign process holds more than this much VRAM. A bare
# CUDA context is ~0.3-0.5 GB, so anything above that is real work.
_BUSY_VRAM_GB = 0.5


@dataclass
class GPUStatus:
    index: int
    name: str
    total_gb: float
    free_gb: float
    util_pct: float
    processes: list[dict] = field(default_factory=list)  # {pid, mem_gb, name}

    @property
    def busy(self) -> bool:
        """True when a foreign process holds non-trivial VRAM on this card."""
        return any(p.get("mem_gb", 0.0) > _BUSY_VRAM_GB for p in self.processes)

    @property
    def clean(self) -> bool:
        return not self.busy


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return out.stdout if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


# -- pure parsers (tested with canned nvidia-smi output) -----------------------


def _parse_gpu_rows(text: str) -> list[dict]:
    """index,name,memory.total,memory.free,utilization.gpu (csv,noheader,nounits)."""
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "name": parts[1],
                "total_gb": float(parts[2]) / 1024.0,
                "free_gb": float(parts[3]) / 1024.0,
                "util_pct": float(parts[4]),
            })
        except (ValueError, IndexError):
            continue
    return rows


def _parse_uuid_rows(text: str) -> dict[int, str]:
    """index,uuid (csv,noheader) -> {index: uuid}."""
    out = {}
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                out[int(parts[0])] = parts[1]
            except ValueError:
                continue
    return out


def _parse_proc_rows(text: str) -> list[dict]:
    """gpu_uuid,pid,used_memory,process_name (csv,noheader,nounits)."""
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",", 3)]
        if len(parts) != 4 or not parts[1].isdigit():
            continue
        rows.append({
            "gpu_uuid": parts[0],
            "pid": int(parts[1]),
            "mem_gb": float(parts[2]) / 1024.0,
            "name": parts[3],
        })
    return rows


def scan_gpus(self_pid: int | None = None) -> list[GPUStatus]:
    """Snapshot every GPU: memory, utilisation, and per-GPU foreign processes.

    ``self_pid`` (default: the current process) is excluded from the foreign
    process list, so a benchmark running inside its own engine doesn't flag
    its own model as a co-tenant.
    """
    if self_pid is None:
        self_pid = os.getpid()
    gpu_rows = _parse_gpu_rows(
        _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"]) or ""
    )
    if not gpu_rows:
        return []

    uuid_by_index = _parse_uuid_rows(
        _run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"]) or ""
    )
    procs = [
        p for p in _parse_proc_rows(
            _run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name",
                  "--format=csv,noheader,nounits"]) or ""
        )
        if p["pid"] != self_pid
    ]
    by_uuid: dict[str, list[dict]] = {}
    for p in procs:
        by_uuid.setdefault(p["gpu_uuid"], []).append(
            {"pid": p["pid"], "mem_gb": p["mem_gb"], "name": p["name"]}
        )

    gpus = []
    for row in gpu_rows:
        uuid = uuid_by_index.get(row["index"], "")
        gpus.append(GPUStatus(
            index=row["index"],
            name=row["name"],
            total_gb=row["total_gb"],
            free_gb=row["free_gb"],
            util_pct=row["util_pct"],
            processes=by_uuid.get(uuid, []),
        ))
    return gpus


def freest_gpu(gpus: list[GPUStatus] | None = None) -> GPUStatus | None:
    """The GPU with the most free VRAM (best benchmark target), or None.

    Preference for a *clean* card is left to the caller — here we report the
    most-free card and let :meth:`GPUStatus.clean` say whether it's usable for
    an uncontaminated timing run.
    """
    if gpus is None:
        gpus = scan_gpus()
    if not gpus:
        return None
    return max(gpus, key=lambda g: g.free_gb)


def co_tenant(gpu: GPUStatus) -> list[dict]:
    """Foreign processes holding non-trivial VRAM on ``gpu`` (empty = clean)."""
    return [p for p in gpu.processes if p.get("mem_gb", 0.0) > _BUSY_VRAM_GB]


# -- phase timing (wraps the pipeline's progress_cb) ----------------------------


class PhaseTimer:
    """Accumulate wall-clock per pipeline phase from the ``progress_cb`` stream.

    The pipeline reports ``("encoding"|"denoising"|"decoding", step, total)``;
    this timer buckets wall-clock into those phases (denoise spans the first to
    the last step).
    """

    def __init__(self):
        self._phases: dict[str, float] = {}
        self._current: str | None = None
        self._t0: float = 0.0

    def __call__(self, phase: str, step: int, total: int) -> None:
        now = time.perf_counter()
        if phase != self._current:
            if self._current is not None:
                self._phases[self._current] = self._phases.get(self._current, 0.0) + (now - self._t0)
            self._current = phase
            self._t0 = now

    def finish(self) -> dict[str, float]:
        """Close the current phase and return {phase: seconds}."""
        now = time.perf_counter()
        if self._current is not None:
            self._phases[self._current] = self._phases.get(self._current, 0.0) + (now - self._t0)
            self._current = None
        return dict(self._phases)
