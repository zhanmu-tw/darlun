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
               active_gpu: int | None = None) -> Any:
    """Build the FastAPI app around a loaded pipeline.

    ``system_info``: optional zero-arg callable returning a dict of GPU/RAM
    metrics (e.g. ``qi.setup.detect_hardware``) for ``/v1/system`` + dashboard.
    ``model_dir``: optional Path to the model directory (for its on-disk size).
    ``active_gpu``: optional CUDA index the engine runs on — the dashboard only
    shows that GPU (co-tenant cards we aren't using are noise).
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, StreamingResponse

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
            return {"gpus": [], "ram_total_gb": 0.0, "ram_free_gb": 0.0}
        hw = system_info()
        if hasattr(hw, "gpus"):  # Hardware dataclass
            gpus = [{"index": g.index, "name": g.name, "total_gb": g.total_gb, "free_gb": g.free_gb}
                    for g in hw.gpus]
            ram_total, ram_free = hw.ram_total_gb, hw.ram_free_gb
        else:  # already a plain dict
            gpus = hw.get("gpus", [])
            ram_total = hw.get("ram_total_gb", 0.0)
            ram_free = hw.get("ram_free_gb", 0.0)
        if active_gpu is not None:
            gpus = [g for g in gpus if g.get("index") == active_gpu]
        return {"gpus": gpus, "ram_total_gb": ram_total, "ram_free_gb": ram_free}

    def _generate(kind: str, params: dict, progress_cb) -> list[str]:
        import torch as _torch

        height, width = _parse_size(params.get("size"))
        seed = params.get("seed")
        results = []
        with _torch.no_grad():  # inference: never build an autograd graph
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
    app = FastAPI(title="QI Engine", version="0.1.0")
    app.add_middleware(_SuppressCancelledMiddleware)
    app.state.manager = manager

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
            "queued": sum(1 for j in manager.recent(1000) if j.status == "queued"),
            "running": sum(1 for j in manager.recent(1000) if j.status == "running"),
        }

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "qi-engine"}]}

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
<html><head><meta charset="utf-8"><title>QI Engine</title><style>
:root{--bg:#0e1116;--panel:#171c24;--line:#262d38;--txt:#dbe2ea;--dim:#7c8794;--acc:#4da3ff}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--txt)}
header{padding:.7rem 1.5rem;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:1rem}
header h1{font-size:1.05rem;margin:0;font-weight:600}header small{color:var(--dim)}
.tabs{display:flex;gap:.25rem;flex:1}
.tab{background:none;border:0;color:var(--dim);padding:.4rem .75rem;cursor:pointer;font-size:.85rem;border-radius:.4rem}
.tab:hover{color:var(--txt);background:#1b2230}
.tab.active{color:var(--txt);background:#262c36;font-weight:600}
.tabcontent{display:none}.tabcontent.active{display:block}
.wrap{display:grid;grid-template-columns:1fr;gap:1rem;padding:1.5rem 1.5rem 1rem}
.statsrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;padding:0 1.5rem 1.5rem}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:.5rem;padding:1rem}
.panel h2{font-size:.8rem;margin:0 0 .75rem;color:var(--dim);text-transform:uppercase;letter-spacing:.06em}
.bar{height:.65rem;background:#0a0d12;border-radius:.3rem;overflow:hidden;margin:.35rem 0 .6rem}
.bar>i{display:block;height:100%;background:var(--acc);width:0;transition:width .5s}
.metric{font-size:.85rem;display:flex;justify-content:space-between;color:var(--dim)}
.metric b{color:var(--txt);font-weight:600}
.gpu{padding:.4rem 0;border-bottom:1px dashed var(--line)}.gpu:last-child{border:0}
table{width:100%;border-collapse:collapse;font-size:.85rem}
th,td{text-align:left;padding:.45rem .5rem;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500;font-size:.75rem;text-transform:uppercase}
.thumb{width:56px;height:56px;object-fit:cover;border-radius:.3rem;background:#000;cursor:zoom-in}
.thumb:hover{outline:2px solid var(--acc)}
.lb{position:fixed;inset:0;background:rgba(5,8,12,.88);display:none;align-items:center;justify-content:center;z-index:20;cursor:zoom-out;flex-direction:column;gap:1rem}
.lb.show{display:flex}
.lb img{max-width:92vw;max-height:86vh;border-radius:.5rem;box-shadow:0 10px 50px rgba(0,0,0,.7)}
.lb .lbmeta{display:flex;gap:1rem;align-items:center}
.lb .lbdl{background:var(--acc);color:#fff;text-decoration:none;padding:.5rem 1rem;border-radius:.4rem;font-size:.85rem;font-weight:600}
.dl{display:inline-block;margin-left:.6rem;color:var(--acc);text-decoration:none;font-size:.75rem}
.about{margin:0 1.5rem 1.5rem;grid-column:1/-1}
.about h3{font-size:.78rem;color:var(--acc);margin:1rem 0 .4rem;text-transform:uppercase;letter-spacing:.05em}
.about .cols{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}
.about p{font-size:.85rem;color:var(--txt);line-height:1.5}
.about ul.ep{margin:.2rem 0;padding:0;list-style:none}
.about ul.ep li{font-size:.83rem;margin:.3rem 0;color:var(--txt)}
code{background:#0a0d12;border:1px solid var(--line);padding:.1rem .35rem;border-radius:.25rem;font-size:.8rem;color:#9ecbff}
pre.code{background:#0a0d12;border:1px solid var(--line);border-radius:.4rem;padding:.7rem .8rem;overflow-x:auto;font-size:.78rem;line-height:1.45;color:#c8d4e0}
@media(max-width:760px){.about .cols{grid-template-columns:1fr}}
.status{display:inline-block;padding:.1rem .45rem;border-radius:.9rem;font-size:.72rem}
.err{color:#ff9b9b;font-size:.72rem;margin-top:.2rem;word-break:break-word}
.pbar{height:.3rem;background:#0a0d12;border-radius:.15rem;overflow:hidden;margin-top:.35rem;max-width:220px}
.pbar>i{display:block;height:100%;background:var(--acc);transition:width .4s}
.ptxt{font-size:.7rem;color:var(--dim);margin-top:.15rem}
.seq{display:flex;align-items:center;gap:.4rem;margin-top:.35rem;flex-wrap:wrap}
.ph{font-size:.68rem;padding:.15rem .5rem;border-radius:.8rem;background:#262c36;color:#9aa6b2;text-transform:uppercase;letter-spacing:.04em;transition:all .3s}
.ph.done{background:#12391f;color:#7ee2a0}
.ph.active{background:#12394d;color:#7ecfee;animation:pulse 1.1s ease-in-out infinite}
.dots{display:inline-flex;gap:2px;align-items:center}
.dot{width:5px;height:5px;border-radius:50%;background:#262c36;transition:background .2s}
.dot.done{background:var(--acc)}
.dot.current{background:var(--acc);animation:pulse .7s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}
.status.succeeded{background:#12391f;color:#7ee2a0}.status.running{background:#12394d;color:#7ecfee}
.status.failed{background:#3d1519;color:#ff9b9b}.status.queued{background:#262c36;color:#9aa6b2}
form{display:flex;gap:.5rem;margin-bottom:1rem}form input{flex:1;background:#0a0d12;border:1px solid var(--line);color:var(--txt);padding:.5rem .7rem;border-radius:.35rem}
form button{background:var(--acc);border:0;color:#fff;padding:.5rem 1rem;border-radius:.35rem;cursor:pointer;font-weight:600}
@media(max-width:760px){.wrap{grid-template-columns:1fr}}
</style></head><body>
<header>
  <h1>QI Engine</h1>
  <nav class="tabs">
    <button class="tab active" data-tab="generate">Generate</button>
    <button class="tab" data-tab="about">About</button>
  </nav>
  <small id="model">__MODEL__ · __FAMILY__</small>
  <small id="status" class="status">…</small>
</header>
<div id="tab-generate" class="tabcontent active">
<div class="statsrow">
  <div class="panel"><h2>GPU</h2><div id="gpus"></div></div>
  <div class="panel"><h2>RAM</h2><div class="bar"><i id="rambar"></i></div>
    <div class="metric"><span>free</span><b id="ramtxt">…</b></div></div>
  <div class="panel"><h2>Info</h2>
    <div class="metric"><span>pinned in VRAM</span><b id="mem-pinned">…</b></div>
    <div class="metric"><span>VRAM resident</span><b id="mem-resident">…</b></div>
    <div class="metric"><span>RAM cache (packed)</span><b id="mem-ram">…</b></div>
    <div class="metric"><span>RAM cache hits</span><b id="mem-hits">…</b></div>
    <div class="metric"><span>read from disk</span><b id="mem-diskread">…</b></div>
    <div class="metric"><span>model on disk</span><b id="mem-disktotal">…</b></div>
  </div>
</div>
<div class="wrap">
  <div class="panel"><h2>Generate</h2>
    <form id="genform"><input id="prompt" placeholder="prompt" value="a tiny orange cat on a windowsill">
      <input id="size" placeholder="1024" style="max-width:6rem"><button>Generate</button></form>
    <h2>Recent</h2><div id="jobs"><p style="color:var(--dim)">loading…</p></div></div>
</div>
</div>
<div id="tab-about" class="tabcontent">
<div class="panel about">
  <h2>About / API</h2>
  <div class="cols">
    <div>
      <h3>Engine</h3>
      <p>QI Engine — self-hosted <b>Qwen-Image 2.1</b> on small GPUs. Weights stream through a
      GPU → RAM → disk hierarchy (layer-streaming with a VRAM pin set, tiled VAE decode, GGUF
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
        <li><code>POST /v1/images/jobs</code> — async, returns <code>{"job_id"}</code></li>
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
curl http://HOST:8081/v1/images/jobs/JOB_ID/download -o cat.png</pre>
  <h3>Parameters</h3>
  <table>
    <tr><th>param</th><th>type</th><th>default</th><th>notes</th></tr>
    <tr><td><code>prompt</code></td><td>string</td><td>—</td><td>text description</td></tr>
    <tr><td><code>size</code></td><td>string</td><td>"1024"</td><td>"WxH" or a square side</td></tr>
    <tr><td><code>n</code></td><td>int</td><td>1</td><td>images per prompt</td></tr>
    <tr><td><code>seed</code></td><td>int</td><td>random</td><td>reproducible output</td></tr>
    <tr><td><code>steps</code></td><td>int</td><td>40</td><td>denoise steps (fewer = faster)</td></tr>
    <tr><td><code>negative_prompt</code></td><td>string</td><td>—</td><td>what to avoid</td></tr>
    <tr><td><code>cfg_scale</code></td><td>float</td><td>1.0</td><td>classifier-free guidance</td></tr>
  </table>
</div>
</div>
<div class="lb" id="lightbox" onclick="closeLightbox()">
  <img id="lightbox-img" alt="">
  <div class="lbmeta">
    <a class="lbdl" id="lightbox-dl" href="#">↓ download</a>
  </div>
</div>
<script>
function renderHeader(h){
  document.getElementById('model').textContent = h.model+' · '+h.family;
  document.getElementById('status').textContent = h.status;
  document.getElementById('status').className = 'status succeeded';
}
function renderGauges(s){
  const g=document.getElementById('gpus'); g.innerHTML='';
  (s.gpus||[]).forEach(x=>{
    const pct = x.total_gb ? 100*(x.total_gb-x.free_gb)/x.total_gb : 0;
    g.insertAdjacentHTML('beforeend', `<div class="gpu"><div class="metric"><span>GPU ${x.index} · ${x.name}</span><b>${x.free_gb.toFixed(1)} GB free</b></div>
      <div class="bar"><i style="width:${pct}%"></i></div><div class="metric"><span>used ${(x.total_gb-x.free_gb).toFixed(1)} / ${x.total_gb.toFixed(0)} GB</span></div></div>`);
  });
  if(!(s.gpus||[]).length) g.innerHTML='<p style="color:var(--dim)">no GPU</p>';
  const rpct = s.ram_total_gb ? 100*(s.ram_total_gb-s.ram_free_gb)/s.ram_total_gb : 0;
  document.getElementById('rambar').style.width = rpct+'%';
  document.getElementById('ramtxt').textContent = `${s.ram_free_gb.toFixed(1)} / ${s.ram_total_gb.toFixed(0)} GB`;
}
const denoiseTotals = new Map();
function seqHTML(j){
  const p = j.progress;
  if(!p) return '';
  if(p.phase === 'denoising') denoiseTotals.set(j.id, p.total);
  const total = denoiseTotals.get(j.id) || 0;
  const encodeDone = p.phase !== 'encoding', encodeActive = p.phase === 'encoding';
  const decodeDone = p.phase === 'decoding', decodeActive = p.phase === 'decoding';
  let dots = '';
  if(total > 0){
    const step = p.phase === 'denoising' ? p.step : (p.phase === 'decoding' ? total : -1);
    for(let i=0;i<total;i++){
      const cls = i < step ? ' done' : (i === step ? ' current' : '');
      dots += `<span class="dot${cls}"></span>`;
    }
  }
  const txt = p.phase==='denoising' ? `${p.step+1}/${total}` : p.phase;
  return `<div class="seq">`+
    `<span class="ph${encodeDone?' done':encodeActive?' active':''}">encode</span>`+
    (dots?`<span class="dots">${dots}</span>`:'')+
    `<span class="ph${decodeDone?' done':decodeActive?' active':''}">decode</span>`+
    `<span class="ptxt">${txt}</span></div>`;
}
function renderJobs(jobs){
  const el=document.getElementById('jobs');
  if(!jobs.length){ el.innerHTML='<p style="color:var(--dim)">none yet</p>'; return; }
  el.innerHTML = '<table><tr><th></th><th>job</th><th>prompt</th><th>status</th><th>secs</th></tr>'+
    jobs.map(j=>{
      const dlHref = `/v1/images/jobs/${j.id}/download`;
      const img = (j.result_b64&&j.result_b64[0]) ? `<img class="thumb" src="data:image/png;base64,${j.result_b64[0]}" onclick="openLightbox(this.src, '${dlHref}')" title="click to enlarge">` : '<div class="thumb"></div>';
      const now = Date.now()/1000;
      const live = (j.status==='running' && j.started) ? `${(now-j.started).toFixed(0)}s` : ((j.started&&j.finished) ? (j.finished-j.started).toFixed(1) : '—');
      const prog = (j.status==='running') ? seqHTML(j) : '';
      const err = j.error ? `<div class="err">${j.error.replace(/</g,'&lt;')}</div>` : '';
      const dl = (j.result_b64&&j.result_b64[0]) ? `<a class="dl" href="/v1/images/jobs/${j.id}/download">↓ download</a>` : '';
      return `<tr><td>${img}</td><td>${j.id}</td><td>${(j.params.prompt_preview||'').replace(/</g,'&lt;')}${prog}${err}${dl}</td><td><span class="status ${j.status}">${j.status}</span></td><td>${live}</td></tr>`;
    }).join('')+'</table>';
}
function renderMemory(e){
  if(!e) return;
  const gb = b => (b/1e9).toFixed(2)+' GB';
  document.getElementById('mem-pinned').textContent = `${e.pinned_blocks}/${e.total_blocks} blocks · ${gb(e.pinned_bytes)}`;
  document.getElementById('mem-resident').textContent = gb(e.resident_bytes);
  document.getElementById('mem-ram').textContent = `${gb(e.ram_cache_bytes)} / ${gb(e.ram_cache_budget)} budget`;
  const n = e.ram_hits + e.ram_misses;
  const rate = n ? Math.round(100*e.ram_hits/n)+'%' : '—';
  document.getElementById('mem-hits').textContent = `${e.ram_hits} hits · ${rate} served from RAM`;
  document.getElementById('mem-diskread').textContent = gb(e.bytes_read);
  document.getElementById('mem-disktotal').textContent = gb(e.disk_bytes);
}
function showTab(name){
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active', t.dataset.tab===name));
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
document.querySelectorAll('.tab').forEach(t=>t.addEventListener('click', ()=>showTab(t.dataset.tab)));
document.getElementById('genform').onsubmit = async (e)=>{
  e.preventDefault();
  const body = {prompt: document.getElementById('prompt').value};
  const size = document.getElementById('size').value.trim();
  if(size) body.size = size;
  const r = await fetch('/v1/images/jobs',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  if(r.ok){
    document.getElementById('prompt').value='';
    // show the new job immediately instead of waiting for the next SSE tick
    fetch('/v1/images/jobs?limit=20').then(x=>x.json()).then(j=>renderJobs(j.jobs||[]));
  } else alert('submit failed: '+r.status);
};
// one SSE connection instead of polling /health + /v1/system + /v1/images/jobs
const es = new EventSource('/dashboard/stream');
es.addEventListener('state', (e)=>{
  const s = JSON.parse(e.data);
  renderHeader(s.health);
  renderGauges(s.system);
  renderMemory(s.engine);
  renderJobs(s.jobs||[]);
});
es.onerror = ()=>{ document.getElementById('status').textContent='offline'; document.getElementById('status').className='status failed'; };
</script></body></html>"""