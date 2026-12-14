"""DARLUN HTTP server — spec §8 interface + OpenAI compat shim + proof surface.

Endpoints:
  GET  /health                    resident model, VRAM, host RSS, last step, cache
  POST /generate                  {prompt, ...} → image/png (spec-native)
  GET  /v1/models                 OpenAI-style model list (shim)
  POST /v1/images/generations     OpenAI shape {created, data:[{b64_json}]} (shim)
  POST /v1/images/jobs            async generation → {"job_id"} (dashboard idiom)
  GET  /v1/images/jobs[/{id}[/download]]
  GET  /dashboard, /dashboard/stream   embedded UI + SSE state feed

The GPU is one serial resource: generations are serialized by a lock (v1 has
no batching — spec §1 non-goal); job-queue workers and sync endpoints share
it. The RSS watchdog runs for the server's lifetime; a violation aborts the
process (spec §2 — the LLM co-tenant wins over serving availability).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..engine.budget import SIZE_MULTIPLE
from ..engine.config import MAX_STEPS, default_steps
from ..engine.metrics import Metrics
from ..engine.prompt import enhance_prompt
from ..engine.watchdog import (
    DEFAULT_LIMIT_MB,
    DEFAULT_SOFT_MB,
    RSSWatchdog,
    read_rss_mb,
)

try:
    from pydantic import BaseModel

    class GenRequest(BaseModel):
        """Module-level so FastAPI resolves it as a body model (function-scope
        definitions + `from __future__ import annotations` silently degrade to
        query params)."""
        prompt: str = ""  # required-ness enforced in _gen_params → uniform 400s
        steps: int | None = None
        seed: int | None = None
        width: int = 1024
        height: int = 1024
        size: str | None = None
except ImportError:  # server extras not installed — cli surfaces a clean error
    GenRequest = None  # type: ignore[assignment]


@dataclass
class EngineHandle:
    """What the server needs from an engine: a pipeline + telemetry sources."""

    pipeline: Any
    metrics: Metrics | None = None
    watchdog: RSSWatchdog | None = None
    model_name: str = "?"
    variant: str | None = None
    family: str = ""                                # display name (dashboard)
    capabilities: tuple = ("text-to-image",)        # advertised via /health
    weights_bytes: int = 0                          # catalog-declared weight size
    started_s: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last: dict = field(default_factory=dict)


def _health(handle: EngineHandle, manager=None) -> dict:
    rss = read_rss_mb()
    wd = handle.watchdog
    out = {
        "status": "ok",
        "model": handle.model_name,
        "variant": handle.variant,
        "family": handle.family or handle.model_name,
        "capabilities": list(handle.capabilities),
        "uptime_s": round(time.time() - handle.started_s, 1),
        "host": {
            "rss_mb": rss.get("vmrss", 0),
            "rss_anon_mb": rss.get("rssanon", 0),
            "rss_limit_mb": wd.limit_mb if wd else DEFAULT_LIMIT_MB,
            "rss_soft_mb": wd.soft_mb if wd else DEFAULT_SOFT_MB,
            # budget/abort key on RssAnon (unreclaimable heap); rss_mb (VmRSS)
            # is informational — it counts reclaimable file-cache, not a threat
            "within_budget": rss.get("rssanon", 0) <= (wd.limit_mb if wd else DEFAULT_LIMIT_MB),
        },
        "last_generation": handle.last,
    }
    if manager is not None:
        jobs = manager.recent(1000)
        out["queued"] = sum(1 for j in jobs if j.status == "queued")
        out["running"] = sum(1 for j in jobs if j.status == "running")
    try:
        import torch
        if torch.cuda.is_available():
            out["vram"] = {
                "allocated_mb": torch.cuda.memory_allocated() // 2**20,
                "reserved_mb": torch.cuda.memory_reserved() // 2**20,
                "free_mb": torch.cuda.mem_get_info()[0] // 2**20,
            }
    except Exception:  # noqa: BLE001 — health must never 500
        pass
    cache = getattr(handle.pipeline, "cache", None)
    if cache is not None:
        out["cache"] = cache.stats()
    return out


def _gen_params(body: dict) -> dict:
    """Validate a generation request body → clean params or raise ValueError."""
    prompt = body.get("prompt")
    if not prompt or not str(prompt).strip():
        raise ValueError("prompt is required")
    params: dict = {"prompt": enhance_prompt(str(prompt))}
    steps = body.get("steps")
    steps = default_steps() if steps is None else int(steps)
    if steps < 1 or steps > MAX_STEPS:
        raise ValueError(f"steps must be 1..{MAX_STEPS} (spec §4: >8 breaks the budget)")
    params["steps"] = steps
    seed = body.get("seed")
    if seed is not None:
        params["seed"] = int(seed)
    w, h = body.get("width", 1024), body.get("height", 1024)
    # OpenAI shim: "size": "WxH"
    size = body.get("size")
    if size:
        try:
            ws, hs = str(size).lower().split("x")
            w, h = int(ws), int(hs)
        except ValueError:
            raise ValueError(f"bad size {size!r} (want 'WxH')") from None
    w, h = int(w), int(h)
    if w % SIZE_MULTIPLE or h % SIZE_MULTIPLE or w <= 0 or h <= 0:
        raise ValueError(f"width/height must be positive multiples of {SIZE_MULTIPLE}")
    params.update(width=w, height=h)
    return params


def create_app(handle: EngineHandle):
    from pathlib import Path

    from fastapi import FastAPI, HTTPException, Response
    from fastapi.responses import (
        HTMLResponse,
        JSONResponse,
        RedirectResponse,
        StreamingResponse,
    )

    from .jobs import JobManager

    app = FastAPI(title="DARLUN", version="1.0.0", docs_url=None, redoc_url=None)

    def _generate(handle: EngineHandle, params: dict, phase_cb=None) -> tuple[bytes, dict]:
        """Serialized generation → (png bytes, headline dict). Raises ValueError."""
        import random

        from ..engine.pipeline import generate_timed

        with handle.lock:  # GPU is one serial resource (spec §1)
            seed = params.get("seed", random.randrange(2**31))
            result = generate_timed(
                handle.pipeline, params["prompt"], seed=seed,
                steps=params.get("steps"), width=params["width"],
                height=params["height"], cache=getattr(handle.pipeline, "cache", None),
                metrics=handle.metrics, phase_cb=phase_cb,
            )
            buf = io.BytesIO()
            result.image.save(buf, format="PNG")
            headline = result.headline()
            handle.last = {"seed": seed, **headline}
            return buf.getvalue(), headline

    # --- job queue (dashboard idiom): one daemon worker; _generate's lock keeps
    # it serialized against the sync endpoints. progress phases map engine → UI.
    _PHASE_UI = {"encode": "encoding", "denoise": "denoising", "decode": "decoding"}

    def _job_run(kind: str, params: dict, progress_cb) -> list[str]:
        if kind != "generation":
            raise ValueError(f"unsupported job kind: {kind!r}")
        p = _gen_params(params)  # re-validate: a bad job fails loudly, not silently
        png, _ = _generate(handle, p, phase_cb=lambda ph, s, t: progress_cb(_PHASE_UI.get(ph, ph), s, t))
        return [base64.b64encode(png).decode("ascii")]

    manager = JobManager(_job_run)
    app.state.manager = manager

    # self-host the dashboard's font + assets (no CDN dependency)
    _static_dir = Path(__file__).parent / "static"
    if _static_dir.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

    def _cpu_percent() -> float:
        """CPU % from a /proc/stat delta vs the previous call (0 on first call
        or non-Linux). One shared sample cell — SSE ticks every 2s."""
        try:
            with open("/proc/stat") as f:
                vals = [int(x) for x in f.readline().split()[1:]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            prev = _cpu_percent.prev
            _cpu_percent.prev = (total, idle)
            if prev is None:
                return 0.0
            dt, di = total - prev[0], idle - prev[1]
            return max(0.0, min(100.0, 100.0 * (dt - di) / dt)) if dt > 0 else 0.0
        except (OSError, ValueError, IndexError):
            return 0.0

    _cpu_percent.prev = None  # type: ignore[attr-defined]

    def _system_report() -> dict:
        out = {"gpus": [], "ram_total_gb": 0.0, "ram_free_gb": 0.0,
               "cpu_cores": 0, "cpu_threads": 0, "cpu_percent": 0.0}
        try:
            import torch
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                out["gpus"].append({"index": i, "name": props.name,
                                    "total_gb": round(total / 2**30, 1),
                                    "free_gb": round(free / 2**30, 1)})
        except Exception:  # noqa: BLE001 — the dashboard must never 500
            pass
        try:
            mem: dict[str, int] = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    mem[k.strip()] = int(v.split()[0])  # kB
            out["ram_total_gb"] = round(mem.get("MemTotal", 0) / 2**20, 1)
            out["ram_free_gb"] = round(mem.get("MemAvailable", 0) / 2**20, 1)
        except (OSError, ValueError):
            pass
        out["cpu_cores"] = os.cpu_count() or 0
        try:
            out["cpu_threads"] = len(os.sched_getaffinity(0))
        except AttributeError:  # non-Linux
            out["cpu_threads"] = out["cpu_cores"]
        out["cpu_percent"] = _cpu_percent()
        return out

    def _engine_report() -> dict:
        """The engine's own footprint: process RSS vs the watchdog budget, VRAM
        residency, embedding-cache stats, declared weight size."""
        rss = read_rss_mb()
        wd = handle.watchdog
        out = {
            "host_rss_mb": rss.get("vmrss", 0),
            "host_rss_anon_mb": rss.get("rssanon", 0),
            "host_limit_mb": wd.limit_mb if wd else DEFAULT_LIMIT_MB,
            "host_soft_mb": wd.soft_mb if wd else DEFAULT_SOFT_MB,
            "weights_bytes": handle.weights_bytes,
        }
        try:
            import torch
            if torch.cuda.is_available():
                out["vram_alloc_mb"] = torch.cuda.memory_allocated() // 2**20
                out["vram_reserved_mb"] = torch.cuda.memory_reserved() // 2**20
                free, total = torch.cuda.mem_get_info()
                out["vram_free_mb"] = free // 2**20
                out["vram_total_mb"] = total // 2**20
        except Exception:  # noqa: BLE001
            pass
        cache = getattr(handle.pipeline, "cache", None)
        if cache is not None:
            out["cache"] = cache.stats()
        return out

    @app.get("/")
    def root():
        return RedirectResponse("/dashboard")

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        html = (_static_dir / "dashboard.html").read_text(encoding="utf-8")
        return html.replace("__MODEL__", handle.model_name).replace(
            "__FAMILY__", handle.family or handle.model_name)

    @app.get("/dashboard/stream")
    async def dashboard_stream():
        """Single SSE stream of {health, system, engine, jobs} — the dashboard
        opens one connection instead of polling (which spammed logs). Client
        disconnects cancel the generator; we swallow the CancelledError."""

        async def gen():
            try:
                while True:
                    state = {
                        "health": _health(handle, manager),
                        "system": _system_report(),
                        "engine": _engine_report(),
                        "jobs": [j.to_dict(include_result=True) for j in manager.recent(20)],
                    }
                    yield f"event: state\ndata: {json.dumps(state)}\n\n"
                    await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                # server shutting down / connection dropped — end cleanly
                return

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/health")
    def health():
        return JSONResponse(_health(handle, manager))

    @app.post("/generate")
    def generate(req: GenRequest):
        try:
            params = _gen_params(req.model_dump())
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        try:
            png, headline = _generate(handle, params)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except RuntimeError as e:
            # EngineNotBuilt et al. — not the client's fault, but not retryable
            return JSONResponse({"error": str(e)}, status_code=503)
        return Response(content=png, media_type="image/png",
                        headers={"X-Darlun-Stats": str(headline)})

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [
            {"id": handle.model_name, "object": "model",
             "owned_by": "darlun", "created": int(handle.started_s)}]}

    @app.post("/v1/images/generations")
    def openai_images(req: GenRequest):
        try:
            params = _gen_params(req.model_dump())
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}},
                                status_code=400)
        try:
            png, headline = _generate(handle, params)
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}},
                                status_code=400)
        except RuntimeError as e:
            return JSONResponse({"error": {"message": str(e), "type": "server_error"}},
                                status_code=503)
        return {"created": int(time.time()),
                "data": [{"b64_json": base64.b64encode(png).decode("ascii")}]}

    # --- async jobs (dashboard idiom, old darlun's contract minus edit) ---

    @app.post("/v1/images/jobs", status_code=202)
    def submit_job(req: GenRequest):
        try:
            params = _gen_params(req.model_dump())
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        job = manager.submit("generation", params)
        return {"job_id": job.id, "status": job.status}

    @app.get("/v1/images/jobs")
    def list_jobs(limit: int = 20):
        return {"jobs": [j.to_dict(include_result=True) for j in manager.recent(limit)]}

    @app.get("/v1/images/jobs/{job_id}")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return job.to_dict()

    @app.get("/v1/images/jobs/{job_id}/download")
    def job_download(job_id: str, index: int = 0):
        job = manager.get(job_id)
        if job is None or not job.result_b64:
            raise HTTPException(status_code=404, detail="no image for this job")
        idx = min(max(index, 0), len(job.result_b64) - 1)
        data = base64.b64decode(job.result_b64[idx])
        return Response(content=data, media_type="image/png",
                        headers={"Content-Disposition": f'attachment; filename="{job_id}-{idx}.png"'})

    return app


def run_server(host: str = "127.0.0.1", port: int = 8080, model: str = "auto",
               quality: str = "high", variant: str | None = None,
               device: str | None = None, metrics_path: str | None = None) -> int:
    """Resolve + load the engine, start the watchdog, serve. Returns exit code."""
    import uvicorn

    from ..catalog import load_catalog
    from ..engine.registry import get_pipeline

    cat = load_catalog()
    name = model if model != "auto" else cat["quality_map"][quality]
    entry = cat["models"][name]
    variants = entry.get("variants") or {}
    variant_entry = (variants.get(variant) if variant else None) or next(iter(variants.values()), None) or {}
    metrics = Metrics(path=metrics_path or "darlun-metrics.jsonl")
    watchdog = RSSWatchdog(metrics=metrics)
    watchdog.start()
    watchdog.set_phase("loading")   # spec §2: ≤2GB transient during weight load
    try:
        pipeline = get_pipeline(name, variant=variant, device=device)
    finally:
        watchdog.set_phase("steady")
    handle = EngineHandle(pipeline=pipeline, metrics=metrics, watchdog=watchdog,
                          model_name=name, variant=variant,
                          family=entry.get("display", name),
                          weights_bytes=int(variant_entry.get("weights_bytes", 0)))
    metrics.event("server_start", model=name, variant=variant, host=host, port=port)
    try:
        uvicorn.run(create_app(handle), host=host, port=port, log_level="info")
    finally:
        watchdog.stop()
        metrics.event("server_stop")
    return 0