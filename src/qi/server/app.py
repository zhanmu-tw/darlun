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


def create_app(pipeline, model_name: str, *, default_steps: int = 40,
               default_cfg: float = 1.0, family: str = "qwen_image21") -> Any:
    """Build the FastAPI app around a loaded pipeline."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse

    def _generate(kind: str, params: dict) -> list[str]:
        height, width = _parse_size(params.get("size"))
        seed = params.get("seed")
        results = []
        for i in range(params.get("n", 1)):
            gen_seed = None if seed is None else seed + i
            if family == "qwen_image21":
                images = pipeline.generate(
                    params["prompt"],
                    height=height, width=width,
                    num_inference_steps=params.get("steps") or default_steps,
                    true_cfg_scale=params.get("cfg_scale") or default_cfg,
                    negative_prompt=params.get("negative_prompt"),
                    seed=gen_seed,
                    output_type="pil",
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
                )
            results.extend(_png_b64(images))
        return results

    manager = JobManager(_generate)
    app = FastAPI(title="QI Engine", version="0.1.0")
    app.state.manager = manager

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": model_name,
            "family": family,
            "queued": sum(1 for j in manager.recent(1000) if j.status == "queued"),
            "running": sum(1 for j in manager.recent(1000) if j.status == "running"),
        }

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "qi-engine"}]}

    @app.post("/v1/images/generations")
    def images_generations(req: GenRequest):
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
        job = manager.submit("generation", req.model_dump(exclude_none=True))
        return {"job_id": job.id, "status": job.status}

    @app.get("/v1/images/jobs/{job_id}")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return job.to_dict()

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

    @app.get("/dashboard")
    def dashboard():
        jobs = manager.recent(10)
        rows = "".join(
            f"<tr><td>{j.id}</td><td>{j.status}</td><td>{str(j.params.get('prompt', ''))[:40]}</td>"
            f"<td>{(j.finished - j.started) if j.started and j.finished else '-'}</td></tr>"
            for j in jobs
        )
        return HTML_PAGE.replace("__MODEL__", model_name).replace("__ROWS__", rows or "<tr><td colspan=4>none yet</td></tr>")

    return app


HTML_PAGE = """<!doctype html>
<html><head><title>QI Engine</title><style>
body{font-family:system-ui;margin:2rem;background:#111;color:#eee}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #333;padding:.4rem .6rem;text-align:left}
.badge{padding:.1rem .5rem;border-radius:.3rem;background:#2a2}
h1{font-weight:600}small{color:#888}
</style></head><body>
<h1>QI Engine <small>__MODEL__</small></h1>
<p><span class="badge">live</span> <a href="/health" style="color:#6cf">/health</a> · <a href="/v1/models" style="color:#6cf">/v1/models</a> · auto-refreshes</p>
<table><tr><th>job</th><th>status</th><th>prompt</th><th>secs</th></tr>__ROWS__</table>
<script>setTimeout(()=>location.reload(),2000)</script>
</body></html>"""