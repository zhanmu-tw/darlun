"""FastAPI server: OpenAI Images-compatible + async jobs + health (DESIGN.md §6).

Endpoints:
  GET  /health                       liveness + loaded model + device
  GET  /v1/models                     OpenAI-style model list
  POST /v1/images/generations         OpenAI-compatible (sync; b64_json)
  POST /v1/images/jobs                async generation -> job id
  GET  /v1/images/jobs/{id}           job status / result
  GET  /v1/images/jobs/{id}/events    SSE progress stream
  GET  /dashboard                     minimal status page (full dashboard: M5)

The pipeline is injected (app factory) so tests and the setup flow can wire
any loaded engine without HTTP.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from typing import Any

from pydantic import BaseModel

from .jobs import JobManager


def _png_b64(images: list) -> list[str]:
    out = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def _parse_size(size: str | None, default: int = 1024) -> tuple[int, int]:
    """OpenAI 'size' is "WxH" (or a square side int) -> (height, width)."""
    if not size:
        return default, default
    if "x" in size:
        w, h = size.lower().split("x")
        return int(h), int(w)
    d = int(size)
    return d, d


# Default max output dimension (px). 1024 is the small-GPU-friendly default;
# decode memory scales with resolution squared, so a bigger card can raise it
# via --max-size. Requests beyond the ceiling are rejected up front.
DEFAULT_MAX_DIMENSION = 1024


def _validate_size(size: str | None, max_dimension: int) -> None:
    """Reject sizes larger than ``max_dimension`` with a clear message."""
    h, w = _parse_size(size)
    if h > max_dimension or w > max_dimension:
        raise ValueError(
            f"size {w}x{h} exceeds the {max_dimension}px limit "
            f"(max {max_dimension}x{max_dimension}); raise --max-size to allow it"
        )


class GenRequest(BaseModel):
    """OpenAI-compatible generation request body (module-level so FastAPI
    resolves it as a body param, not a query param)."""

    prompt: str
    model: str | None = None
    size: str | None = None
    n: int = 1
    seed: int | None = None
    steps: int | None = None
    negative_prompt: str | None = None
    cfg_scale: float | None = None


class EditRequest(BaseModel):
    """Instruction-based image editing (i2i) request body.

    ``images``: one or more PNG/JPEG images as base64 strings (``data:`` URL
    prefixes are accepted and stripped). The ``prompt`` is the edit
    instruction ("add blue flowers to this image"). No ``negative_prompt`` /
    ``cfg_scale``: the edit path runs on distilled no-CFG models (FLUX.3).
    ``size`` is optional — it defaults to the (first) reference's size.
    """

    prompt: str
    images: list[str]
    model: str | None = None
    size: str | None = None
    n: int = 1
    seed: int | None = None
    steps: int | None = None


# Edit-input guardrails (DoS surface: decode + VAE encode cost per reference).
MAX_EDIT_IMAGES = 10                 # FLUX.3 supports up to 10 references
MAX_EDIT_IMAGE_BYTES = 20 * 1024 * 1024


def _decode_image_b64(data: str):
    """base64 (with optional data-URL prefix) -> PIL.Image (ValueError on
    anything that isn't a decodable image)."""
    import base64 as _b64
    import io as _io

    from PIL import Image

    if data.startswith("data:"):
        _, _, data = data.partition(",")
    try:
        raw = _b64.b64decode(data, validate=True)
    except Exception as exc:
        raise ValueError(f"image is not valid base64: {exc}") from exc
    if len(raw) > MAX_EDIT_IMAGE_BYTES:
        raise ValueError(f"image is {len(raw)} bytes, over the {MAX_EDIT_IMAGE_BYTES} byte limit")
    try:
        return Image.open(_io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(f"not a readable image: {exc}") from exc


def _capabilities_for(family: str, pipeline) -> list[str]:
    """Advertised capabilities: the catalog vocabulary (t2i/edit), with the
    edit flag following the loaded pipeline's actual `edit()` entry point."""
    caps = ["t2i"]
    if callable(getattr(pipeline, "edit", None)):
        caps.append("edit")
    return caps


class _SuppressCancelledMiddleware:
    """Swallow the CancelledError raised by Starlette's SSE `listen_for_disconnect`
    task when uvicorn force-cancels on graceful-shutdown timeout. Without this,
    Ctrl-C logs a scary-looking (but harmless) "Exception in ASGI application"
    traceback. The server is already exiting; there is nothing to report."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        except asyncio.CancelledError:
            pass


def create_app(pipeline, model_name: str, *, default_steps: int = 40,
               default_cfg: float = 1.0, family: str = "qwen_image21",
               system_info: Any = None, model_dir: Any = None,
               active_gpu: int | None = None,
               default_negative_prompt: str | None = None,
               max_dimension: int = DEFAULT_MAX_DIMENSION,
               capabilities: list[str] | None = None) -> Any:
    """Build the FastAPI app around a loaded pipeline.

    ``system_info``: optional zero-arg callable returning a dict of GPU/RAM
    metrics (e.g. ``darlun.setup.detect_hardware``) for ``/v1/system`` + dashboard.
    ``model_dir``: optional Path to the model directory (for its on-disk size).
    ``active_gpu``: optional CUDA index the engine runs on — the dashboard only
    shows that GPU (co-tenant cards we aren't using are noise).
    ``capabilities``: advertised model capabilities (catalog vocabulary:
    ``t2i``, ``edit``); by default derived from the pipeline (edit iff it
    exposes an ``edit()`` entry point).
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, StreamingResponse

    capabilities = list(capabilities) if capabilities is not None else _capabilities_for(family, pipeline)
    can_edit = "edit" in capabilities

    def _dir_size(path) -> int:
        if path is None:
            return 0
        from pathlib import Path

        p = Path(path)
        if not p.is_dir():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    _model_dir_size = _dir_size(model_dir)

    def _engine_report():
        report = {}
        mr = getattr(pipeline, "memory_report", None)
        if mr is not None:
            report = mr()
        report["disk_bytes"] = _model_dir_size
        return report

    def _system_report():
        if system_info is None:
            return {"gpus": [], "ram_total_gb": 0.0, "ram_free_gb": 0.0,
                    "cpu_cores": 0, "cpu_threads": 0, "cpu_percent": 0.0}
        hw = system_info()
        if hasattr(hw, "gpus"):  # Hardware dataclass
            gpus = [{"index": g.index, "name": g.name, "total_gb": g.total_gb, "free_gb": g.free_gb}
                    for g in hw.gpus]
            ram_total, ram_free = hw.ram_total_gb, hw.ram_free_gb
            cpu_cores, cpu_threads, cpu_percent = hw.cpu_cores, hw.cpu_threads, hw.cpu_percent
        else:  # already a plain dict
            gpus = hw.get("gpus", [])
            ram_total = hw.get("ram_total_gb", 0.0)
            ram_free = hw.get("ram_free_gb", 0.0)
            cpu_cores = hw.get("cpu_cores", 0)
            cpu_threads = hw.get("cpu_threads", 0)
            cpu_percent = hw.get("cpu_percent", 0.0)
        if active_gpu is not None:
            gpus = [g for g in gpus if g.get("index") == active_gpu]
        return {"gpus": gpus, "ram_total_gb": ram_total, "ram_free_gb": ram_free,
                "cpu_cores": cpu_cores, "cpu_threads": cpu_threads, "cpu_percent": cpu_percent}

    def _generate(kind: str, params: dict, progress_cb) -> list[str]:
        import torch as _torch

        height, width = _parse_size(params.get("size"))
        seed = params.get("seed")
        results = []
        with _torch.no_grad():  # inference: never build an autograd graph
            for i in range(params.get("n", 1)):
                gen_seed = None if seed is None else seed + i
                if kind == "edit":
                    # instruction editing (FLUX.3): references arrive as base64
                    # in the job params, decode once per image request
                    refs = [_decode_image_b64(b) for b in params["images"]]
                    size = params.get("size")
                    images = pipeline.edit(
                        params["prompt"], refs,
                        height=height if size else None,
                        width=width if size else None,
                        num_inference_steps=params.get("steps") or default_steps,
                        seed=gen_seed,
                        output_type="pil",
                        progress_cb=progress_cb,
                    )
                    results.extend(_png_b64(images))
                    continue
                if family == "qwen_image21":
                    images = pipeline.generate(
                        params["prompt"],
                        height=height, width=width,
                        num_inference_steps=params.get("steps") or default_steps,
                        true_cfg_scale=params.get("cfg_scale") or default_cfg,
                        negative_prompt=params.get("negative_prompt", default_negative_prompt),
                        seed=gen_seed,
                        output_type="pil",
                        progress_cb=progress_cb,
                    )
                elif family == "flux3":
                    # distilled FLUX.3 samples without CFG — no cfg_scale/negative
                    images = pipeline.generate(
                        params["prompt"],
                        height=height, width=width,
                        num_inference_steps=params.get("steps") or default_steps,
                        seed=gen_seed,
                        output_type="pil",
                        progress_cb=progress_cb,
                    )
                else:  # legacy qwen_image family
                    images = pipeline.generate(
                        params["prompt"],
                        height=height, width=width,
                        num_inference_steps=params.get("steps") or default_steps,
                        true_cfg_scale=params.get("cfg_scale", 4.0),
                        negative_prompt=params.get("negative_prompt"),
                        seed=gen_seed,
                        output_type="pil",
                        progress_cb=progress_cb,
                    )
                results.extend(_png_b64(images))
        return results

    manager = JobManager(_generate)
    app = FastAPI(title="Darlun", version="0.1.0")
    app.add_middleware(_SuppressCancelledMiddleware)
    app.state.manager = manager

    # self-host the dashboard's font + any static assets (no CDN dependency)
    from pathlib import Path as _Path

    _static_dir = _Path(__file__).parent / "static"
    if _static_dir.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

    @app.get("/")
    def root():
        from fastapi.responses import RedirectResponse

        return RedirectResponse("/dashboard")

    @app.get("/favicon.ico")
    def favicon():
        from fastapi.responses import Response

        return Response(status_code=204)

    @app.get("/health")
    def health():
        return _health()

    @app.get("/dashboard/stream")
    async def dashboard_stream():
        """Single SSE stream of {health, system, engine, jobs} — the dashboard
        opens one connection instead of polling (which spammed logs). Client
        disconnects are handled by Starlette's own listen_for_disconnect (which
        cancels this generator); we just need to swallow the CancelledError."""

        async def gen():
            try:
                while True:
                    state = {
                        "health": _health(),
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

    def _health():
        return {
            "status": "ok",
            "model": model_name,
            "family": family,
            "capabilities": capabilities,
            "queued": sum(1 for j in manager.recent(1000) if j.status == "queued"),
            "running": sum(1 for j in manager.recent(1000) if j.status == "running"),
        }

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "darlun",
                                            "capabilities": capabilities}]}

    @app.get("/v1/system")
    def system():
        return _system_report()

    @app.get("/v1/engine")
    def engine():
        return _engine_report()

    @app.get("/v1/images/jobs")
    def list_jobs(limit: int = 20):
        return {"jobs": [j.to_dict(include_result=True) for j in manager.recent(limit)]}

    @app.post("/v1/images/generations")
    def images_generations(req: GenRequest):
        try:
            _validate_size(req.size, max_dimension)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = manager.wait_sync("generation", req.model_dump(exclude_none=True), timeout=1800)
        if job.status != "succeeded":
            raise HTTPException(status_code=500, detail=job.error or job.status)
        return {
            "created": int(job.created),
            "model": model_name,
            "data": [{"b64_json": b} for b in job.result_b64],
        }

    @app.post("/v1/images/jobs", status_code=202)
    def submit_job(req: GenRequest):
        try:
            _validate_size(req.size, max_dimension)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = manager.submit("generation", req.model_dump(exclude_none=True))
        return {"job_id": job.id, "status": job.status}

    def _validate_edit(req: EditRequest) -> None:
        """Up-front checks so bad requests fail with 400 at submit, not as a
        failed job: capability, image count, decodability, output size."""
        if not can_edit:
            raise HTTPException(
                status_code=400,
                detail=f"model {model_name} does not support editing (capabilities: {capabilities})",
            )
        if not 1 <= len(req.images) <= MAX_EDIT_IMAGES:
            raise HTTPException(
                status_code=400,
                detail=f"images must hold 1..{MAX_EDIT_IMAGES} base64 images, got {len(req.images)}",
            )
        for img in req.images:
            try:
                _decode_image_b64(img)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            _validate_size(req.size, max_dimension)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/images/edits")
    def images_edits(req: EditRequest):
        """Instruction-based image editing (sync). OpenAI's /edits is multipart
        form-data; we use the JSON/jobs idiom of this server instead (base64
        images), matching /v1/images/generations."""
        _validate_edit(req)
        job = manager.wait_sync("edit", req.model_dump(exclude_none=True), timeout=1800)
        if job.status != "succeeded":
            raise HTTPException(status_code=500, detail=job.error or job.status)
        return {
            "created": int(job.created),
            "model": model_name,
            "data": [{"b64_json": b} for b in job.result_b64],
        }

    @app.post("/v1/images/edits/jobs", status_code=202)
    def submit_edit_job(req: EditRequest):
        _validate_edit(req)
        job = manager.submit("edit", req.model_dump(exclude_none=True))
        return {"job_id": job.id, "status": job.status}

    @app.get("/v1/images/jobs/{job_id}")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return job.to_dict()

    @app.get("/v1/images/jobs/{job_id}/download")
    def job_download(job_id: str, index: int = 0):
        from fastapi.responses import Response

        job = manager.get(job_id)
        if job is None or not job.result_b64:
            raise HTTPException(status_code=404, detail="no image for this job")
        idx = min(max(index, 0), len(job.result_b64) - 1)
        data = base64.b64decode(job.result_b64[idx])
        return Response(
            content=data,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{job_id}-{idx}.png"'},
        )

    @app.get("/v1/images/jobs/{job_id}/events")
    async def job_events(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")

        async def stream():
            last = None
            while True:
                cur = job.status
                if cur != last:
                    yield f"event: status\ndata: {json.dumps({'id': job.id, 'status': cur})}\n\n"
                    last = cur
                if cur in ("succeeded", "failed"):
                    payload = job.to_dict()
                    done = {"id": payload["id"], "status": payload["status"]}
                    if "error" in payload:
                        done["error"] = payload["error"]
                    yield f"event: done\ndata: {json.dumps(done)}\n\n"
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return HTML_PAGE.replace("__MODEL__", model_name).replace("__FAMILY__", family)

    return app


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Darlun</title><style>
@font-face{font-family:"Space Grotesk";src:url("/static/fonts/space-grotesk-latin-wght.woff2") format("woff2-variations");font-weight:300 700;font-display:swap;unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD}
@font-face{font-family:"Space Grotesk";src:url("/static/fonts/space-grotesk-latin-ext-wght.woff2") format("woff2-variations");font-weight:300 700;font-display:swap;unicode-range:U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF}
:root{
  --darlun-bg:#0d0f16;--darlun-surface:#151824;--darlun-surface-2:#1c1f2d;
  --darlun-line:#2a2e40;--darlun-line-soft:#222636;
  --darlun-ink:#eef0f6;--darlun-ink-soft:#c8ccda;--darlun-ink-muted:#8e94a8;--darlun-icon:#c8ccda;
  --darlun-accent:#8b7cf6;--darlun-accent-hover:#9d8cff;--darlun-accent-ink:#140d2b;
  --darlun-accent-tint:rgba(139,124,246,.14);--darlun-accent-text:#a99cff;
  --darlun-info:#4aa8ff;--darlun-info-tint:rgba(74,168,255,.14);--darlun-info-text:#7cc4ff;
  --darlun-warn:#f5b53d;--darlun-warn-tint:rgba(245,181,61,.14);--darlun-warn-text:#f8c96a;
  --darlun-danger:#ff5a6e;--darlun-danger-tint:rgba(255,90,110,.14);--darlun-danger-text:#ff8a98;
  --darlun-focus:#8b7cf6;--darlun-code-bg:#0a0c12;--darlun-code-ink:#e6e9ec;
  --darlun-sh-card:0 1px 2px rgba(0,0,0,.4);
  --darlun-sh-bar:0 12px 32px rgba(0,0,0,.45),0 2px 6px rgba(0,0,0,.35);
  --darlun-sh-pop:0 16px 48px rgba(0,0,0,.55),0 1px 3px rgba(0,0,0,.4);
  --darlun-ease:cubic-bezier(.2,.7,.2,1);--darlun-dur:160ms;
  --darlun-font:"Space Grotesk",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --darlun-font-mono:ui-monospace,"SF Mono","Cascadia Code",Consolas,monospace;
  --darlun-fs-xs:12px;--darlun-fs-sm:13px;--darlun-fs-md:14px;--darlun-fs-base:16px;--darlun-fs-lg:18px;--darlun-fs-xl:24px;--darlun-fs-stat:32px;
  --darlun-r-sm:8px;--darlun-r-md:14px;--darlun-r-lg:20px;--darlun-r-xl:24px;--darlun-r-pill:9999px;
  color-scheme:dark;
}
*,*::before,*::after{box-sizing:border-box}
html,body{margin:0;background:var(--darlun-bg);color:var(--darlun-ink);font-family:var(--darlun-font);font-size:var(--darlun-fs-base);line-height:1.55;-webkit-font-smoothing:antialiased}
a{color:var(--darlun-accent-text);text-decoration:none}a:hover{text-decoration:underline}
:focus-visible{outline:2px solid var(--darlun-focus);outline-offset:2px}
/* header */
.darlun-header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:16px;height:60px;padding:0 24px;background:var(--darlun-surface);border-bottom:1px solid var(--darlun-line)}
.darlun-header__brand{font-weight:700;font-size:var(--darlun-fs-lg);letter-spacing:-.01em}
.darlun-header__spacer{flex:1}
/* status pill */
.darlun-pill{display:inline-flex;align-items:center;gap:8px;height:30px;padding:0 12px;border-radius:var(--darlun-r-pill);border:1px solid var(--darlun-line);background:var(--darlun-surface-2);font-size:var(--darlun-fs-sm);font-weight:500;color:var(--darlun-ink-soft);font-variant-numeric:tabular-nums}
.darlun-pill__dot{width:8px;height:8px;border-radius:50%;background:var(--darlun-ink-muted)}
.darlun-pill[data-state="generating"] .darlun-pill__dot,.darlun-pill[data-state="denoising"] .darlun-pill__dot,.darlun-pill[data-state="decoding"] .darlun-pill__dot{background:var(--darlun-accent);box-shadow:0 0 0 4px var(--darlun-accent-tint)}
.darlun-pill[data-state="encoding"] .darlun-pill__dot{background:var(--darlun-info);box-shadow:0 0 0 4px var(--darlun-info-tint)}
.darlun-pill[data-state="queued"] .darlun-pill__dot{background:var(--darlun-warn)}
.darlun-pill[data-state="error"] .darlun-pill__dot{background:var(--darlun-danger)}
/* tabs */
.darlun-tabs{display:flex;gap:4px;padding:4px;background:var(--darlun-surface-2);border:1px solid var(--darlun-line);border-radius:var(--darlun-r-md)}
.darlun-tab{display:inline-flex;align-items:center;gap:8px;height:36px;padding:0 14px;border:0;border-radius:10px;background:transparent;color:var(--darlun-ink-muted);font:500 var(--darlun-fs-md)/1 var(--darlun-font);cursor:pointer}
.darlun-tab:hover{color:var(--darlun-ink)}
.darlun-tab.active{background:var(--darlun-surface);color:var(--darlun-ink);font-weight:700;box-shadow:var(--darlun-sh-card)}
.tabcontent{display:none}.tabcontent.active{display:block}
/* layout */
.monitor{max-width:min(100%,1200px);margin:0 auto;padding:24px;display:flex;flex-direction:column;gap:20px}
.card-title{font-weight:700;font-size:var(--darlun-fs-base);color:var(--darlun-ink)}
.muted{color:var(--darlun-ink-muted)}
/* card */
.darlun-card{background:var(--darlun-surface);border:1px solid var(--darlun-line);border-radius:var(--darlun-r-lg);box-shadow:var(--darlun-sh-card);padding:20px;min-width:0}
/* state card */
.state-card{display:flex;flex-direction:column;gap:12px}
.state-card__head{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.state-card__row{display:flex;justify-content:space-between;gap:16px;font-size:var(--darlun-fs-sm);font-weight:500;font-variant-numeric:tabular-nums}
/* progress */
.darlun-progress{height:8px;border-radius:var(--darlun-r-pill);background:var(--darlun-surface-2);border:1px solid var(--darlun-line-soft);overflow:hidden}
.darlun-progress__bar{height:100%;border-radius:inherit;background:var(--darlun-accent);transition:width var(--darlun-dur) var(--darlun-ease);width:0}
.darlun-progress__bar.indeterminate{animation:sweep 1.4s var(--darlun-ease) infinite;width:40%}
@keyframes sweep{0%{margin-left:-40%}100%{margin-left:100%}}
.darlun-progress[data-tone="info"] .darlun-progress__bar{background:var(--darlun-info)}
/* metrics grid */
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.metric-card{padding:16px 20px}
.darlun-metric{display:flex;flex-direction:column;gap:10px}
.darlun-metric__label{display:flex;align-items:center;gap:8px;font-size:var(--darlun-fs-sm);font-weight:500;color:var(--darlun-ink-muted)}
.darlun-metric__value{font-weight:700;font-size:var(--darlun-fs-stat);line-height:1;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.darlun-metric__value small{font-size:var(--darlun-fs-md);font-weight:500;color:var(--darlun-ink-muted);margin-left:4px}
.darlun-metric__sub{font-size:var(--darlun-fs-xs);color:var(--darlun-ink-muted);font-variant-numeric:tabular-nums}
/* table */
.darlun-table{width:100%;border-collapse:collapse;font-size:var(--darlun-fs-md);font-variant-numeric:tabular-nums}
.darlun-table th{text-align:left;font-weight:500;font-size:var(--darlun-fs-xs);letter-spacing:.04em;text-transform:uppercase;color:var(--darlun-ink-muted);padding:10px 12px;border-bottom:1px solid var(--darlun-line)}
.darlun-table td{padding:12px;border-bottom:1px solid var(--darlun-line-soft);color:var(--darlun-ink-soft);vertical-align:top}
.darlun-table tr:hover td{background:var(--darlun-surface-2)}
/* badges */
.darlun-badge{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;border-radius:var(--darlun-r-pill);font-size:var(--darlun-fs-xs);font-weight:700;background:var(--darlun-surface-2);color:var(--darlun-ink-muted);border:1px solid var(--darlun-line)}
.darlun-badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.darlun-badge.on[data-s="idle"]{background:var(--darlun-surface-2);color:var(--darlun-ink-soft);border-color:var(--darlun-line)}
.darlun-badge.on[data-s="encoding"]{background:var(--darlun-info-tint);color:var(--darlun-info-text);border-color:transparent}
.darlun-badge.on[data-s="denoising"],.darlun-badge.on[data-s="decoding"]{background:var(--darlun-accent-tint);color:var(--darlun-accent-text);border-color:transparent}
.darlun-badge.on[data-s="queued"]{background:var(--darlun-warn-tint);color:var(--darlun-warn-text);border-color:transparent}
.darlun-badge.on[data-s="error"]{background:var(--darlun-danger-tint);color:var(--darlun-danger-text);border-color:transparent}
/* buttons */
.darlun-btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;height:42px;padding:0 18px;border-radius:var(--darlun-r-md);border:0;font:700 var(--darlun-fs-md)/1 var(--darlun-font);cursor:pointer;transition:background var(--darlun-dur),transform 120ms;text-decoration:none}
.darlun-btn:active{transform:translateY(1px)}
.darlun-btn--primary{background:var(--darlun-accent);color:var(--darlun-accent-ink);box-shadow:0 6px 16px rgba(139,124,246,.32),inset 0 1px 0 rgba(255,255,255,.18)}
.darlun-btn--primary:hover{background:var(--darlun-accent-hover)}
/* form */
.darlun-input{height:44px;padding:0 14px;border-radius:var(--darlun-r-md);border:1.5px solid var(--darlun-line);background:var(--darlun-surface);color:var(--darlun-ink);font:400 var(--darlun-fs-md) var(--darlun-font)}
.darlun-input:focus{outline:0;border-color:var(--darlun-focus);box-shadow:0 0 0 3px rgba(123,147,255,.2)}
textarea.darlun-input{height:auto;min-height:48px;padding:10px 14px;resize:vertical;line-height:1.5}
.gen-form{display:flex;flex-direction:column;gap:12px}
.gen-bar{display:flex;align-items:center;gap:8px}
.gen-bar .darlun-input{width:7rem;flex:none}
.gen-bar .spacer{flex:1}
/* thumbs + lightbox */
.thumb{width:56px;height:56px;object-fit:cover;border-radius:var(--darlun-r-sm);background:#000;cursor:zoom-in;border:1px solid var(--darlun-line);display:block}
.thumb:hover{outline:2px solid var(--darlun-accent)}
/* running indicator + thumbnail skeleton */
.run-pill{display:inline-flex;align-items:center;gap:6px;height:22px;padding:0 10px;border-radius:var(--darlun-r-pill);font-size:var(--darlun-fs-xs);font-weight:700;background:var(--darlun-info-tint);color:var(--darlun-info-text);margin-left:8px;white-space:nowrap;vertical-align:middle}
.run-pill::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor;animation:pulse 1.1s ease-in-out infinite}
.thumb--skeleton{cursor:default;background:linear-gradient(110deg,var(--darlun-surface-2) 8%,var(--darlun-line) 18%,var(--darlun-surface-2) 33%);background-size:200% 100%;animation:shimmer 1.3s linear infinite;border-color:var(--darlun-line)}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
@keyframes shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
.lb{position:fixed;inset:0;background:rgba(5,8,12,.88);display:none;align-items:center;justify-content:center;z-index:20;cursor:zoom-out;flex-direction:column;gap:16px}
.lb.show{display:flex}
.lb img{max-width:92vw;max-height:86vh;border-radius:var(--darlun-r-md);box-shadow:var(--darlun-sh-pop)}
.lbmeta{display:flex;gap:16px;align-items:center}
/* status badges */
.status{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;border-radius:var(--darlun-r-pill);font-size:var(--darlun-fs-xs);font-weight:700;background:var(--darlun-surface-2);color:var(--darlun-ink-muted);border:1px solid var(--darlun-line)}
.status::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.status.succeeded{background:var(--darlun-accent-tint);color:var(--darlun-accent-text);border-color:transparent}
.status.running{background:var(--darlun-info-tint);color:var(--darlun-info-text);border-color:transparent}
.status.failed{background:var(--darlun-danger-tint);color:var(--darlun-danger-text);border-color:transparent}
.status.queued{background:var(--darlun-warn-tint);color:var(--darlun-warn-text);border-color:transparent}
.err{color:var(--darlun-danger-text);font-size:var(--darlun-fs-xs);margin-top:4px;word-break:break-word}
.dl{display:inline-block;margin-left:8px;color:var(--darlun-accent-text);text-decoration:none;font-size:var(--darlun-fs-xs)}
/* about */
.about-cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.about h3{font-size:var(--darlun-fs-sm);color:var(--darlun-accent-text);margin:20px 0 8px;text-transform:uppercase;letter-spacing:.05em;font-weight:700}
.about h3:first-child{margin-top:0}
.about p{font-size:var(--darlun-fs-md);color:var(--darlun-ink-soft);line-height:1.55;margin:0 0 8px}
.about ul.ep{margin:0;padding:0;list-style:none}
.about ul.ep li{font-size:var(--darlun-fs-md);margin:6px 0;color:var(--darlun-ink-soft)}
code{background:var(--darlun-code-bg);border:1px solid var(--darlun-line);padding:1px 6px;border-radius:6px;font:400 .9em var(--darlun-font-mono);color:#a99cff}
pre.code{background:var(--darlun-code-bg);border:1px solid var(--darlun-line);border-radius:var(--darlun-r-md);padding:14px;overflow-x:auto;font:400 13px/1.6 var(--darlun-font-mono);color:var(--darlun-code-ink);margin:0}
@media(max-width:760px){.about-cols{grid-template-columns:1fr}.monitor{padding:16px}.darlun-header{padding:0 16px}.metrics{grid-template-columns:1fr}}
</style></head><body>
<header class="darlun-header">
  <span class="darlun-header__brand">Darlun</span>
  <nav class="darlun-tabs">
    <button class="darlun-tab active" data-tab="generate">Generate</button>
    <button class="darlun-tab" data-tab="edit" id="edit-tab" style="display:none">Edit</button>
    <button class="darlun-tab" data-tab="about">About</button>
  </nav>
  <span class="darlun-header__spacer"></span>
  <small class="muted" id="model">__MODEL__</small>
  <span class="darlun-pill" id="status-pill"><span class="darlun-pill__dot"></span><span id="status">Idle</span></span>
</header>
<div id="tab-generate" class="tabcontent active">
<div class="monitor">
  <div class="darlun-card state-card">
    <div class="state-card__head">
      <span class="card-title">Engine state</span>
      <span class="badges" id="state-badges">
        <span class="darlun-badge on" data-s="idle">Idle</span>
        <span class="darlun-badge" data-s="queued">Queued</span>
        <span class="darlun-badge" data-s="encoding">Encoding</span>
        <span class="darlun-badge" data-s="denoising">Denoising</span>
        <span class="darlun-badge" data-s="decoding">Decoding</span>
        <span class="darlun-badge" data-s="error">Error</span>
      </span>
    </div>
    <div class="state-card__row">
      <span id="state-label">Waiting for a request</span>
      <span class="muted" id="state-detail"></span>
    </div>
    <div class="darlun-progress"><div class="darlun-progress__bar" id="state-bar"></div></div>
  </div>

  <div class="metrics">
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="The GPU this engine runs on">GPU</span>
      <span class="darlun-metric__value" id="gpu-value">–</span>
      <span class="darlun-metric__sub" id="gpu-sub">…</span>
    </div></div>
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="Host system memory">System RAM</span>
      <span class="darlun-metric__value" id="ram-value">–</span>
      <span class="darlun-metric__sub" id="ram-sub">…</span>
    </div></div>
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="Host CPU utilisation">CPU</span>
      <span class="darlun-metric__value" id="cpu-value">–</span>
      <span class="darlun-metric__sub" id="cpu-sub">…</span>
    </div></div>
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="Weights kept resident in VRAM (the pin set)">Pinned in VRAM</span>
      <span class="darlun-metric__value" id="mem-pinned-v">–</span>
      <span class="darlun-metric__sub" id="mem-pinned-s">…</span>
    </div></div>
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="Packed weights cached in RAM (streamed per step)">RAM cache</span>
      <span class="darlun-metric__value" id="mem-ram-v">–</span>
      <span class="darlun-metric__sub" id="mem-ram-s">…</span>
    </div></div>
    <div class="darlun-card metric-card"><div class="darlun-metric">
      <span class="darlun-metric__label" title="Model files on disk">Model on disk</span>
      <span class="darlun-metric__value" id="mem-disk-v">–</span>
      <span class="darlun-metric__sub" id="mem-disk-s">…</span>
    </div></div>
  </div>

  <form class="darlun-card gen-form" id="genform">
    <span class="card-title">Generate</span>
    <textarea class="darlun-input" id="prompt" rows="2" placeholder="Describe the image…"></textarea>
    <input class="darlun-input" id="negprompt" placeholder="negative prompt (optional — enables true CFG, ~2× slower)">
    <div class="gen-bar">
      <input class="darlun-input" id="size" placeholder="1024">
      <span class="spacer"></span>
      <button class="darlun-btn darlun-btn--primary" type="submit">Generate</button>
    </div>
  </form>

  <div class="darlun-card">
    <span class="card-title">Recent</span>
    <div id="jobs"><p class="muted">loading…</p></div>
  </div>
</div>
</div>
<div id="tab-edit" class="tabcontent">
<div class="monitor">
  <form class="darlun-card gen-form" id="editform">
    <span class="card-title">Edit (image-to-image)</span>
    <p class="muted" style="margin:0;font-size:var(--darlun-fs-sm)">Describe the change — e.g. “add blue flowers to this image”. One reference is kept whole; several share a grid.</p>
    <textarea class="darlun-input" id="edit-prompt" rows="2" placeholder="Edit instruction…"></textarea>
    <input class="darlun-input" id="edit-files" type="file" accept="image/*" multiple style="padding:11px 14px">
    <div id="edit-previews" style="display:flex;gap:8px;flex-wrap:wrap"></div>
    <div class="gen-bar">
      <input class="darlun-input" id="edit-size" placeholder="size (default: reference)">
      <span class="spacer"></span>
      <button class="darlun-btn darlun-btn--primary" type="submit">Apply edit</button>
    </div>
  </form>
</div>
</div>
<div id="tab-about" class="tabcontent">
<div class="monitor">
  <div class="darlun-card about">
    <h2 class="card-title">About</h2>
    <div class="about-cols">
      <div>
        <h3>Engine</h3>
        <p>Darlun — self-hosted <b>Qwen-Image 2.1</b> on small GPUs. Weights stream through a
        GPU → RAM → disk hierarchy (layer-streaming with a VRAM pin set, full-res VAE decode, GGUF
        quantization), verified bit-exact against the diffusers reference. Model: <code>__MODEL__</code>
        · family <code>__FAMILY__</code> · serving at <code>/v1/images</code>.</p>
        <h3>Integrations</h3>
        <p>OpenWebUI: Settings → Images &amp; Videos → OpenAI-compatible → base URL <code>http://HOST:8081</code>.
        MCP / agents: point the image tool at <code>POST /v1/images/generations</code>.</p>
      </div>
      <div>
        <h3>Endpoints</h3>
        <ul class="ep">
          <li><code>POST /v1/images/generations</code> — OpenAI-compatible (sync)</li>
          <li><code>POST /v1/images/edits</code> — instruction editing (sync; needs an edit-capable model)</li>
          <li><code>POST /v1/images/jobs</code> — async, returns <code>{"job_id"}</code></li>
          <li><code>POST /v1/images/edits/jobs</code> — async edit (<code>{"prompt", "images":[b64]}</code>)</li>
          <li><code>GET /v1/images/jobs/{id}</code> — status + result</li>
          <li><code>GET /v1/images/jobs/{id}/download</code> — PNG file</li>
          <li><code>GET /v1/models</code> · <code>/health</code> · <code>/v1/system</code></li>
        </ul>
      </div>
    </div>
    <h3>Try it</h3>
    <pre class="code"># synchronous, OpenAI-compatible
curl -X POST http://HOST:8081/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "a tiny orange cat on a windowsill", "size": "1024x1024", "seed": 42, "steps": 40}'

# async: submit, poll, download
curl -X POST http://HOST:8081/v1/images/jobs \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "a tiny orange cat on a windowsill", "seed": 42}'
curl http://HOST:8081/v1/images/jobs/JOB_ID          # -> status + result_b64
curl http://HOST:8081/v1/images/jobs/JOB_ID/download -o cat.png

# edit an image (edit-capable models; see /v1/models capabilities)
curl -X POST http://HOST:8081/v1/images/edits \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "add blue flowers to this image", "images": ["<base64 png>"]}'</pre>
    <h3>Parameters</h3>
    <table class="darlun-table">
      <tr><th>param</th><th>type</th><th>default</th><th>notes</th></tr>
      <tr><td><code>prompt</code></td><td>string</td><td>—</td><td>text description</td></tr>
      <tr><td><code>size</code></td><td>string</td><td>"1024"</td><td>"WxH" or a square side; max 1024</td></tr>
      <tr><td><code>n</code></td><td>int</td><td>1</td><td>images per prompt</td></tr>
      <tr><td><code>seed</code></td><td>int</td><td>random</td><td>reproducible output</td></tr>
      <tr><td><code>steps</code></td><td>int</td><td>40</td><td>denoise steps (fewer = faster)</td></tr>
      <tr><td><code>negative_prompt</code></td><td>string</td><td>—</td><td>what to avoid</td></tr>
      <tr><td><code>cfg_scale</code></td><td>float</td><td>1.0</td><td>classifier-free guidance</td></tr>
      <tr><td><code>images</code></td><td>string[]</td><td>—</td><td>edit jobs: base64 reference images (1..10)</td></tr>
    </table>
  </div>
</div>
</div>
<div class="lb" id="lightbox" onclick="closeLightbox()">
  <img id="lightbox-img" alt="">
  <div class="lbmeta">
    <a class="darlun-btn darlun-btn--primary" id="lightbox-dl" href="#">↓ download</a>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
const gbFmt = b => (b/1e9).toFixed(2)+' GB';
function renderHeader(h){
  $('model').textContent = h.model;
  $('model').title = h.model+' · '+h.family;
  const canEdit = (h.capabilities||[]).includes('edit');
  $('edit-tab').style.display = canEdit ? '' : 'none';
}
function renderState(jobs){
  const run = jobs.find(j=>j.status==='running');
  const queued = jobs.find(j=>j.status==='queued');
  const failed = jobs.find(j=>j.status==='failed');
  let state = 'idle', label = 'Waiting for a request', detail = '';
  let pct = 0, indet = false;
  if(run){
    const ph = (run.progress||{}).phase;
    if(ph === 'encoding'){ state='encoding'; label='Encoding prompt'; detail='text encoder streaming from disk'; indet=true; }
    else if(ph === 'denoising'){ state='denoising'; const t=run.progress.total||0; label=`Denoising ${(run.progress.step||0)+1}/${t}`; detail='diffusion steps'; pct=t?100*(run.progress.step+1)/t:0; }
    else if(ph === 'decoding'){ state='decoding'; label='Decoding'; detail='full-res VAE decode'; pct=100; }
    else { state='denoising'; label='Generating'; indet=true; }
  } else if(queued){ state='queued'; label='Queued'; detail='waiting for the engine'; }
  else if(failed){ state='error'; label='Error'; detail=failed.error||''; }
  document.querySelectorAll('#state-badges .darlun-badge').forEach(b=>b.classList.toggle('on', b.dataset.s===state));
  $('state-label').textContent = label;
  $('state-detail').textContent = detail;
  const bar = $('state-bar');
  bar.classList.toggle('indeterminate', indet);
  bar.style.width = indet ? '' : pct+'%';
  $('status-pill').dataset.state = state;
  $('status').textContent = label;
}
function renderSystem(s){
  const g = (s.gpus||[])[0];
  if(g){
    const used = g.total_gb - g.free_gb;
    $('gpu-value').innerHTML = `${g.free_gb.toFixed(1)}<small>GB free</small>`;
    $('gpu-sub').textContent = `GPU ${g.index} · ${g.name} · used ${used.toFixed(1)} / ${g.total_gb.toFixed(0)} GB`;
  } else {
    $('gpu-value').textContent = '–';
    $('gpu-sub').textContent = 'no GPU detected';
  }
  if(s.ram_total_gb){
    const used = s.ram_total_gb - s.ram_free_gb;
    $('ram-value').innerHTML = `${s.ram_free_gb.toFixed(1)}<small>/ ${s.ram_total_gb.toFixed(0)} GB</small>`;
    $('ram-sub').textContent = `${used.toFixed(1)} GB used`;
  }
  if(s.cpu_threads){
    $('cpu-value').innerHTML = `${(s.cpu_percent||0).toFixed(0)}<small>%</small>`;
    $('cpu-sub').textContent = `${s.cpu_cores} cores · ${s.cpu_threads} threads`;
  }
}
function renderJobs(jobs){
  const el=$('jobs');
  if(!jobs.length){ el.innerHTML='<p class="muted">none yet</p>'; return; }
  el.innerHTML = '<table class="darlun-table"><tr><th></th><th>job</th><th>prompt</th><th>secs</th></tr>'+
    jobs.map(j=>{
      const dlHref = `/v1/images/jobs/${j.id}/download`;
      const running = j.status==='running';
      const img = (j.result_b64&&j.result_b64[0])
        ? `<img class="thumb" src="data:image/png;base64,${j.result_b64[0]}" onclick="openLightbox(this.src,'${dlHref}')" title="click to enlarge">`
        : (running ? '<div class="thumb thumb--skeleton"></div>' : '<div class="thumb"></div>');
      const now = Date.now()/1000;
      const live = (running && j.started) ? `${(now-j.started).toFixed(0)}s` : ((j.started&&j.finished) ? (j.finished-j.started).toFixed(1) : '—');
      const pill = running ? '<span class="run-pill">Generating</span>' : '';
      const kindPill = j.kind==='edit' ? '<span class="run-pill" style="background:var(--darlun-accent-tint);color:var(--darlun-accent-text)">edit</span>' : '';
      const err = j.error ? `<div class="err">${j.error.replace(/</g,'&lt;')}</div>` : '';
      const dl = (j.result_b64&&j.result_b64[0]) ? `<a class="dl" href="${dlHref}">↓ download</a>` : '';
      return `<tr><td>${img}</td><td class="muted">${j.id.slice(0,8)}</td><td>${(j.params.prompt_preview||'').replace(/</g,'&lt;')}${kindPill}${pill}${err}${dl}</td><td>${live}</td></tr>`;
    }).join('')+'</table>';
}
function renderMemory(e){
  if(!e) return;
  $('mem-pinned-v').innerHTML = gbFmt(e.pinned_bytes).replace(' GB','<small>GB</small>');
  $('mem-pinned-s').textContent = `${e.pinned_blocks}/${e.total_blocks} blocks · resident ${gbFmt(e.resident_bytes)}`;
  const n = e.ram_hits + e.ram_misses;
  const rate = n ? Math.round(100*e.ram_hits/n)+'%' : '—';
  $('mem-ram-v').innerHTML = gbFmt(e.ram_cache_bytes).replace(' GB','<small>GB</small>');
  $('mem-ram-s').textContent = `${rate} served from RAM · ${e.ram_hits} hits`;
  $('mem-disk-v').innerHTML = gbFmt(e.disk_bytes).replace(' GB','<small>GB</small>');
  $('mem-disk-s').textContent = `read ${gbFmt(e.bytes_read)} from disk`;
}
function showTab(name){
  document.querySelectorAll('.darlun-tab').forEach(t=>t.classList.toggle('active', t.dataset.tab===name));
  document.querySelectorAll('.tabcontent').forEach(c=>c.classList.toggle('active', c.id==='tab-'+name));
}
function openLightbox(src, dl){
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox-dl').href = dl;
  document.getElementById('lightbox').classList.add('show');
}
function closeLightbox(){
  document.getElementById('lightbox').classList.remove('show');
}
document.addEventListener('keydown', e=>{ if(e.key==='Escape') closeLightbox(); });
document.querySelectorAll('.darlun-tab').forEach(t=>t.addEventListener('click', ()=>showTab(t.dataset.tab)));
document.getElementById('genform').onsubmit = async (e)=>{  e.preventDefault();
  const body = {prompt: document.getElementById('prompt').value};
  const size = document.getElementById('size').value.trim();
  if(size) body.size = size;
  const neg = document.getElementById('negprompt').value.trim();
  if(neg) body.negative_prompt = neg;
  const r = await fetch('/v1/images/jobs',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  if(r.ok){
    document.getElementById('prompt').value='';
    // show the new job immediately instead of waiting for the next SSE tick
    fetch('/v1/images/jobs?limit=20').then(x=>x.json()).then(j=>renderJobs(j.jobs||[]));
  } else {
    let msg = 'submit failed: '+r.status;
    try { const e = await r.json(); if(e.detail) msg = e.detail; } catch(_){}
    alert(msg);
  }
};
// --- edit tab: files -> base64 -> POST /v1/images/edits/jobs ---
function readFileB64(file){
  return new Promise((res, rej)=>{
    const r = new FileReader();
    r.onload = ()=> res(String(r.result).split(',',2)[1]);  // strip data-URL prefix
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}
document.getElementById('edit-files').addEventListener('change', (e)=>{
  const box = document.getElementById('edit-previews');
  box.innerHTML = '';
  for(const f of e.target.files){
    const img = document.createElement('img');
    img.className = 'thumb';
    img.src = URL.createObjectURL(f);
    box.appendChild(img);
  }
});
document.getElementById('editform').onsubmit = async (e)=>{
  e.preventDefault();
  const files = document.getElementById('edit-files').files;
  if(!files.length){ alert('choose at least one image'); return; }
  const images = await Promise.all([...files].map(readFileB64));
  const body = {prompt: document.getElementById('edit-prompt').value, images};
  const size = document.getElementById('edit-size').value.trim();
  if(size) body.size = size;
  const r = await fetch('/v1/images/edits/jobs',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  if(r.ok){
    document.getElementById('edit-prompt').value='';
    document.getElementById('edit-files').value='';
    document.getElementById('edit-previews').innerHTML='';
    fetch('/v1/images/jobs?limit=20').then(x=>x.json()).then(j=>renderJobs(j.jobs||[]));
    showTab('generate');
  } else {
    let msg = 'submit failed: '+r.status;
    try { const e = await r.json(); if(e.detail) msg = e.detail; } catch(_){}
    alert(msg);
  }
};
// one SSE connection instead of polling /health + /v1/system + /v1/images/jobs
const es = new EventSource('/dashboard/stream');
es.addEventListener('state', (e)=>{
  const s = JSON.parse(e.data);
  renderHeader(s.health);
  renderState(s.jobs||[]);
  renderSystem(s.system);
  renderMemory(s.engine);
  renderJobs(s.jobs||[]);
});
es.onerror = ()=>{ $('status').textContent='offline'; $('status-pill').dataset.state='error'; };
</script></body></html>"""