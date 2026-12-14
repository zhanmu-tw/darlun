"""Server API — spec §8 endpoints + OpenAI shim, tested with a dummy engine."""

import base64
import io

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import time

import torch
from fastapi.testclient import TestClient
from PIL import Image

from darlun.engine.watchdog import DEFAULT_LIMIT_MB
from darlun.server.api import EngineHandle, create_app


class Dummy:
    name = "dummy"
    steps_default = 4
    max_steps = 8

    def encode(self, prompt, **kw):
        return (torch.randn(1, 16, 8),)

    def denoise(self, embeds, *, seed, steps, width, height, step_cb=None):
        x = embeds[0]
        for i in range(steps):
            t0 = time.perf_counter()
            x = x + 0.001 * (seed + i)
            if step_cb:
                step_cb(i, time.perf_counter() - t0)
        return (x,)

    def decode(self, latents):
        return Image.new("RGB", (16, 16), (10, 200, 90))


@pytest.fixture()
def client():
    handle = EngineHandle(pipeline=Dummy(), model_name="flux-schnell", variant="q8")
    return TestClient(create_app(handle)), handle


def test_health_is_the_proof_surface(client):
    c, handle = client
    r = c.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok"
    assert h["model"] == "flux-schnell"
    assert h["variant"] == "q8"
    assert h["host"]["rss_mb"] > 0
    assert h["host"]["rss_limit_mb"] == DEFAULT_LIMIT_MB
    assert h["host"]["within_budget"] is True
    assert "uptime_s" in h


def test_health_budget_keys_on_anon_not_vmrss(client, monkeypatch):
    """API-level regression for the container restart loop: a huge VmRSS from
    reclaimable page-cache (weight mmap / lib mappings) with a small RssAnon
    must still report within_budget — only the unreclaimable heap is the
    co-tenant threat, and only it gates the budget."""
    import darlun.server.api as api

    monkeypatch.setattr(api, "read_rss_mb",
                        lambda *a, **k: {"vmrss": 5705, "rssanon": 436,
                                         "rssfile": 5100, "rssshmem": 100})
    c, _ = client
    h = c.get("/health").json()["host"]
    assert h["rss_mb"] == 5705            # VmRSS still reported …
    assert h["rss_anon_mb"] == 436
    assert h["within_budget"] is True     # … but it doesn't gate the budget


def test_generate_returns_png(client):
    c, _ = client
    r = c.post("/generate", json={"prompt": "a cat", "seed": 1, "width": 64, "height": 64})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:4] == b"\x89PNG"
    img = Image.open(io.BytesIO(r.content))
    assert img.size == (16, 16)


def test_generate_validates_prompt(client):
    c, _ = client
    assert c.post("/generate", json={"prompt": ""}).status_code == 400
    assert c.post("/generate", json={}).status_code == 400


def test_generate_caps_steps(client):
    c, _ = client
    r = c.post("/generate", json={"prompt": "cat", "steps": 9})
    assert r.status_code == 400
    assert "budget" in r.json()["error"]


def test_steps_default_is_8(client, monkeypatch):
    monkeypatch.delenv("DARLUN_STEPS", raising=False)
    c, _ = client
    c.post("/generate", json={"prompt": "cat", "width": 64, "height": 64})
    assert c.get("/health").json()["last_generation"]["steps"] == 8


def test_steps_env_override(client, monkeypatch):
    monkeypatch.setenv("DARLUN_STEPS", "3")
    c, _ = client
    c.post("/generate", json={"prompt": "cat", "width": 64, "height": 64})
    assert c.get("/health").json()["last_generation"]["steps"] == 3


def test_prompt_enhancement_opt_in(monkeypatch):
    from darlun.engine.prompt import DEFAULT_SUFFIX
    from darlun.server.api import EngineHandle, create_app

    monkeypatch.setenv("DARLUN_PROMPT_ENHANCE", "on")
    seen: list[str] = []

    class Capturing(Dummy):
        def encode(self, prompt, **kw):
            seen.append(prompt)
            return super().encode(prompt, **kw)

    handle = EngineHandle(pipeline=Capturing(), model_name="sdxl-lightning")
    c = TestClient(create_app(handle))
    c.post("/generate", json={"prompt": "a banana", "width": 64, "height": 64})
    assert seen and seen[0] == f"a banana, {DEFAULT_SUFFIX}"


def test_prompt_enhancement_off_by_default(monkeypatch):
    from darlun.server.api import EngineHandle, create_app

    monkeypatch.delenv("DARLUN_PROMPT_ENHANCE", raising=False)
    seen: list[str] = []

    class Capturing(Dummy):
        def encode(self, prompt, **kw):
            seen.append(prompt)
            return super().encode(prompt, **kw)

    handle = EngineHandle(pipeline=Capturing(), model_name="sdxl-lightning")
    c = TestClient(create_app(handle))
    c.post("/generate", json={"prompt": "a banana", "width": 64, "height": 64})
    assert seen and seen[0] == "a banana"


def test_generate_validates_size(client):
    c, _ = client
    r = c.post("/generate", json={"prompt": "cat", "width": 1000, "height": 1024})
    assert r.status_code == 400
    assert "multiples" in r.json()["error"]


def test_openai_size_string(client):
    c, _ = client
    r = c.post("/generate", json={"prompt": "cat", "size": "768x1344"})
    assert r.status_code == 200


def test_openai_shim_shape(client):
    c, _ = client
    r = c.post("/v1/images/generations",
               json={"prompt": "a cat", "seed": 3, "width": 64, "height": 64})
    assert r.status_code == 200
    body = r.json()
    assert body["created"] > 0
    png = base64.b64decode(body["data"][0]["b64_json"])
    assert png[:4] == b"\x89PNG"


def test_openai_shim_error_shape(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "cat", "steps": 12})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "message" in err


def test_v1_models_lists_engine(client):
    c, _ = client
    r = c.get("/v1/models")
    assert r.status_code == 200
    assert r.json()["data"][0]["id"] == "flux-schnell"


def test_last_generation_tracked(client):
    c, handle = client
    c.post("/generate", json={"prompt": "cat", "seed": 5, "steps": 2,
                              "width": 64, "height": 64})
    h = c.get("/health").json()
    assert h["last_generation"]["seed"] == 5
    assert h["last_generation"]["steps"] == 2
    assert "time_to_final_image" in h["last_generation"]


# --- dashboard + jobs (M4 rewire) ---

def test_root_redirects_to_dashboard(client):
    c, _ = client
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/dashboard"


def test_dashboard_renders_with_model_substituted(client):
    c, _ = client
    r = c.get("/dashboard")
    assert r.status_code == 200
    assert "flux-schnell" in r.text           # __MODEL__ substituted
    assert "__MODEL__" not in r.text
    assert "__FAMILY__" not in r.text
    assert "editform" not in r.text           # old edit UI is gone
    assert "negprompt" not in r.text          # guidance-free: no negative prompt


def test_health_reports_family_capabilities_and_queue(client):
    c, _ = client
    h = c.get("/health").json()
    assert h["family"] == "flux-schnell"      # handle set no family → model name
    assert h["capabilities"] == ["text-to-image"]
    assert h["queued"] == 0
    assert h["running"] == 0


def test_job_lifecycle_submit_status_download(client):
    import time as _time

    c, _ = client
    r = c.post("/v1/images/jobs",
               json={"prompt": "a cat", "seed": 7, "width": 64, "height": 64})
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    job = {}
    for _ in range(200):                      # daemon worker: poll till done
        job = c.get(f"/v1/images/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            break
        _time.sleep(0.05)
    assert job["status"] == "succeeded", job.get("error")
    png = base64.b64decode(job["result_b64"][0])
    assert png[:4] == b"\x89PNG"

    r = c.get(f"/v1/images/jobs/{job_id}/download")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content == png

    ids = [j["id"] for j in c.get("/v1/images/jobs?limit=5").json()["jobs"]]
    assert job_id in ids


def test_job_rejects_bad_prompt(client):
    c, _ = client
    assert c.post("/v1/images/jobs", json={"prompt": " "}).status_code == 400
    assert c.get("/v1/images/jobs/nope").status_code == 404


def test_dashboard_stream_sse(client):
    import json as _json

    c, _ = client
    with c.stream("GET", "/dashboard/stream") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("data: "):
                state = _json.loads(line[len("data: "):])
                assert state["health"]["model"] == "flux-schnell"
                assert "system" in state and "engine" in state and "jobs" in state
                break