"""Job queue for long generations (DESIGN.md §6.2).

The GPU is one worker: generations run serialized on a single-thread executor.
Jobs carry coarse status (queued/running/succeeded/failed) + timing; per-step
progress lands with the M2 scheduler hooks.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger("qi.server.jobs")


@dataclass
class Job:
    id: str
    kind: str  # "generation" | "edit"
    params: dict[str, Any]
    status: str = "queued"  # queued | running | succeeded | failed
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result_b64: list[str] = field(default_factory=list)  # PNG base64, one per image
    error: str | None = None
    progress: dict | None = None  # {"phase": str, "step": int, "total": int}

    def to_dict(self, include_result: bool = True) -> dict:
        d = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "params": {k: v for k, v in self.params.items() if k != "prompt"} | {"prompt_preview": str(self.params.get("prompt", ""))[:60]},
        }
        if include_result:
            d["result_b64"] = self.result_b64
        if self.error:
            d["error"] = self.error
        if self.progress:
            d["progress"] = self.progress
        return d


class JobManager:
    """Serialized single-worker job runner."""

    def __init__(self, run_fn):
        """run_fn(kind, params, progress_cb) -> list of PNG-base64 strings
        (blocking); progress_cb(phase, step, total) reports coarse progress."""
        self._run_fn = run_fn
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qi-gen")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, params: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params)
        with self._lock:
            self._jobs[job.id] = job

        def _progress(phase: str, step: int, total: int):
            job.progress = {"phase": phase, "step": step, "total": total}

        def _work():
            job.status = "running"
            job.started = time.time()
            logger.info("job %s started (%s): %r", job.id, kind, str(params.get("prompt", ""))[:60])
            try:
                job.result_b64 = self._run_fn(kind, params, _progress)
                job.status = "succeeded"
                logger.info("job %s succeeded in %.1fs", job.id, time.time() - job.started)
            except Exception as exc:  # surfaced via the job API AND the log
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                logger.exception("job %s (%s) failed", job.id, kind)
            finally:
                job.finished = time.time()

        self._executor.submit(_work)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 20) -> list[Job]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)
        return jobs[:limit]

    def wait_sync(self, kind: str, params: dict, timeout: float | None = None) -> Job:
        """Submit and block (for the OpenAI-compatible sync endpoint)."""
        job = self.submit(kind, params)
        while job.status in ("queued", "running"):
            time.sleep(0.05)
            if timeout is not None and time.time() - job.created > timeout:
                job.status = "failed"
                job.error = "timeout"
                break
        return job