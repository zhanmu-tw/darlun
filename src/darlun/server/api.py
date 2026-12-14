"""DARLUN HTTP server — spec §8 interface + OpenAI compat shim + proof surface.

Endpoints:
  GET  /health                    resident model, VRAM, host RSS, last step, cache
  POST /generate                  {prompt, ...} → image/png (spec-native)
  GET  /v1/models                 OpenAI-style model list (shim)
  POST /v1/images/generations     OpenAI shape {created, data:[{b64_json}]} (shim)

The GPU is one serial resource: generations are serialized by a lock (v1 has
no batching — spec §1 non-goal). The RSS watchdog runs for the server's
lifetime; a violation aborts the process (spec §2 — the LLM co-tenant wins
over serving availability).

The dashboard (old darlun's embedded UI, operator decision 2026-12-14: keep)
lands in M4 as static files wired to /health + the generation endpoints.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..engine.budget import SIZE_MULTIPLE
from ..engine.metrics import Metrics
from ..engine.watchdog import DEFAULT_LIMIT_MB, DEFAULT_SOFT_MB, RSSWatchdog, read_rss_mb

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

MAX_STEPS = 8


@dataclass
class EngineHandle:
    """What the server needs from an engine: a pipeline + telemetry sources."""

    pipeline: Any
    metrics: Metrics | None = None
    watchdog: RSSWatchdog | None = None
    model_name: str = "?"
    variant: str | None = None
    started_s: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last: dict = field(default_factory=dict)


def _health(handle: EngineHandle) -> dict:
    rss = read_rss_mb()
    wd = handle.watchdog
    out = {
        "status": "ok",
        "model": handle.model_name,
        "variant": handle.variant,
        "uptime_s": round(time.time() - handle.started_s, 1),
        "host": {
            "rss_mb": rss.get("vmrss", 0),
            "rss_anon_mb": rss.get("rssanon", 0),
            "rss_limit_mb": wd.limit_mb if wd else DEFAULT_LIMIT_MB,
            "rss_soft_mb": wd.soft_mb if wd else DEFAULT_SOFT_MB,
            "within_budget": rss.get("vmrss", 0) <= (wd.limit_mb if wd else DEFAULT_LIMIT_MB),
        },
        "last_generation": handle.last,
    }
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
    params: dict = {"prompt": str(prompt)}
    steps = body.get("steps")
    if steps is not None:
        steps = int(steps)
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
    from fastapi import FastAPI, Response
    from fastapi.responses import JSONResponse

    app = FastAPI(title="DARLUN", version="1.0.0", docs_url=None, redoc_url=None)

    def _generate(handle: EngineHandle, params: dict) -> tuple[bytes, dict]:
        """Serialized generation → (png bytes, headline dict). Raises ValueError."""
        import random

        from ..engine.pipeline import generate_timed

        with handle.lock:  # GPU is one serial resource (spec §1)
            seed = params.get("seed", random.randrange(2**31))
            result = generate_timed(
                handle.pipeline, params["prompt"], seed=seed,
                steps=params.get("steps"), width=params["width"],
                height=params["height"], cache=getattr(handle.pipeline, "cache", None),
                metrics=handle.metrics,
            )
            buf = io.BytesIO()
            result.image.save(buf, format="PNG")
            headline = result.headline()
            handle.last = {"seed": seed, **headline}
            return buf.getvalue(), headline

    @app.get("/health")
    def health():
        return JSONResponse(_health(handle))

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
    metrics = Metrics(path=metrics_path or "darlun-metrics.jsonl")
    watchdog = RSSWatchdog(metrics=metrics)
    watchdog.start()
    watchdog.set_phase("loading")   # spec §2: ≤2GB transient during weight load
    try:
        pipeline = get_pipeline(name, variant=variant, device=device)
    finally:
        watchdog.set_phase("steady")
    handle = EngineHandle(pipeline=pipeline, metrics=metrics, watchdog=watchdog,
                          model_name=name, variant=variant)
    metrics.event("server_start", model=name, variant=variant, host=host, port=port)
    try:
        uvicorn.run(create_app(handle), host=host, port=port, log_level="info")
    finally:
        watchdog.stop()
        metrics.event("server_stop")
    return 0