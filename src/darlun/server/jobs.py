"""Job queue for long generations (DESIGN.md §6.2).

The GPU is one worker: generations run serialized on a single-thread executor.
Jobs carry coarse status (queued/running/succeeded/failed) + timing; per-step
progress lands with the M2 scheduler hooks.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("darlun.server.jobs")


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
        # `images` carries base64 reference payloads (edit jobs): keep them out
        # of every status/dashboard payload, expose only the count
        params = {
            k: v for k, v in self.params.items() if k not in ("prompt", "images")
        } | {"prompt_preview": str(self.params.get("prompt", ""))[:60]}
        if "images" in self.params:
            params["n_images"] = len(self.params["images"] or [])
        d = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "params": params,
        }
        if include_result:
            d["result_b64"] = self.result_b64
        if self.error:
            d["error"] = self.error
        if self.progress:
            d["progress"] = self.progress
        return d


class JobManager:
    """Serialized single-worker job runner (daemon thread: never blocks exit)."""

    def __init__(self, run_fn):
        """run_fn(kind, params, progress_cb) -> list of PNG-base64 strings
        (blocking); progress_cb(phase, step, total) reports coarse progress."""
        self._run_fn = run_fn
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="darlun-gen")
        self._worker.start()

    def _worker_loop(self):
        while True:
            job, kind, params = self._queue.get()
            self._run_job(job, kind, params)

    def _run_job(self, job: Job, kind: str, params: dict):
        def _progress(phase: str, step: int, total: int):
            job.progress = {"phase": phase, "step": step, "total": total}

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

    def submit(self, kind: str, params: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params)
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put((job, kind, params))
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