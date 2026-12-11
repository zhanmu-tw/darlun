"""Unit: server mechanics (routes, jobs, b64, SSE, dashboard) with a stub pipeline.

The engine itself is covered by the T1 oracle tests; this exercises the HTTP
surface: OpenAI-compatible sync generation, async jobs, status, SSE events,
model list, health, dashboard.
"""

from __future__ import annotations

import base64
import json
import io
import time

import pytest

pytest.importorskip("fastapi")

from PIL import Image  # noqa: E402

from darlun.server.app import create_app  # noqa: E402


class StubPipeline:
    """Returns deterministic tiny RGBA images; records call params."""

    family = "qwen_image21"

    def __init__(self):
        self.calls = []

    def memory_report(self):
        return {
            "vram_allocated_bytes": 0, "pinned_blocks": 3, "total_blocks": 32,
            "pinned_bytes": 1_500_000_000, "resident_bytes": 500_000_000,
            "streamed_bytes": 12_000_000_000, "ram_cache_bytes": 4_000_000_000,
            "ram_cache_budget": 8_000_000_000, "ram_hits": 100, "ram_misses": 5,
            "bytes_read": 7_000_000_000,
        }

    def generate(self, prompt, *, height, width, num_inference_steps,
                 true_cfg_scale, negative_prompt, seed, output_type, progress_cb=None):
        self.calls.append(dict(prompt=prompt, height=height, width=width,
                               steps=num_inference_steps, seed=seed))
        if progress_cb:
            progress_cb("denoising", 0, num_inference_steps)
        img = Image.new("RGBA", (max(width, 8), max(height, 8)), (255, 0, 0, 255))
        return [img] if output_type == "pil" else img


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    stub = StubPipeline()
    app = create_app(stub, "stub-model", family="qwen_image21", default_steps=4)
    return TestClient(app), stub


def test_health_and_models(client):
    c, _ = client
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model"] == "stub-model"
    m = c.get("/v1/models").json()
    assert m["data"][0]["id"] == "stub-model"


def test_sync_generation_openai_shape(client):
    c, stub = client
    r = c.post("/v1/images/generations", json={"prompt": "a cat", "size": "64x32", "seed": 7})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "stub-model" and "created" in body
    raw = base64.b64decode(body["data"][0]["b64_json"])
    img = Image.open(io.BytesIO(raw))
    assert img.format == "PNG" and img.size == (64, 32)  # W=64, H=32 from "64x32"
    assert stub.calls[0]["steps"] == 4  # default_steps applied
    assert stub.calls[0]["seed"] == 7


def test_size_cap_rejects_over_1024(client):
    c, _ = client
    for size in ("2048x2048", "1024x1536", "1536", "4096"):
        r = c.post("/v1/images/generations", json={"prompt": "big", "size": size})
        assert r.status_code == 400, size
        assert "1024" in r.json()["detail"]
    # the boundary itself is fine
    ok = c.post("/v1/images/generations", json={"prompt": "ok", "size": "1024x1024"})
    assert ok.status_code == 200


def test_size_cap_is_configurable():
    """A bigger card can raise the ceiling (default is the 4-8 GB-friendly 1024)."""
    from fastapi.testclient import TestClient

    app = create_app(StubPipeline(), "m", family="qwen_image21", max_dimension=2048)
    c = TestClient(app)
    ok = c.post("/v1/images/generations", json={"prompt": "big", "size": "2048x2048"})
    assert ok.status_code == 200
    over = c.post("/v1/images/generations", json={"prompt": "huge", "size": "4096x4096"})
    assert over.status_code == 400
    assert "2048" in over.json()["detail"]


def test_async_jobs_flow(client):
    c, _ = client
    r = c.post("/v1/images/jobs", json={"prompt": "a dog", "size": "8x8"})
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    # poll until terminal (stub is instant; bounded anyway)
    for _ in range(100):
        status = c.get(f"/v1/images/jobs/{job_id}").json()
        if status["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert status["status"] == "succeeded"
    raw = base64.b64decode(status["result_b64"][0])
    assert Image.open(io.BytesIO(raw)).format == "PNG"


def test_job_events_sse(client):
    c, _ = client
    job_id = c.post("/v1/images/jobs", json={"prompt": "x"}).json()["job_id"]
    with c.stream("GET", f"/v1/images/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        text = "".join(chunk for chunk in resp.iter_text())
    assert "event: status" in text and "event: done" in text


def test_dashboard_renders(client):
    c, _ = client
    r = c.get("/dashboard")
    assert "text/html" in r.headers["content-type"]  # rendered, not raw JSON text
    assert "stub-model" in r.text          # header model label
    assert "Generate" in r.text             # the generate tab
    assert ">About<" in r.text              # the about tab (renamed)
    assert "Pinned in VRAM" in r.text       # the memory metric card
    assert "/v1/images/generations" in r.text
    assert "space-grotesk-latin-wght.woff2" in r.text  # self-hosted font


def test_engine_endpoint(client):
    c, _ = client
    e = c.get("/v1/engine").json()
    assert "pinned_bytes" in e and "ram_cache_bytes" in e and "disk_bytes" in e


def test_root_redirects_to_dashboard(client):
    c, _ = client
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (307, 302)
    assert r.headers["location"] == "/dashboard"


def test_system_endpoint_and_jobs_list(client):
    c, _ = client
    sys = c.get("/v1/system").json()
    assert sys["gpus"] == []  # no system_info provider wired in the stub test
    c.post("/v1/images/jobs", json={"prompt": "list me"})
    time.sleep(0.1)
    jobs = c.get("/v1/images/jobs?limit=5").json()["jobs"]
    assert any(j["status"] in ("succeeded", "running") for j in jobs)
    assert jobs[0]["params"]["prompt_preview"] == "list me"


def test_system_endpoint_uses_provider():
    from fastapi.testclient import TestClient

    app = create_app(StubPipeline(), "m", family="qwen_image21",
                     system_info=lambda: {"gpus": [{"index": 0, "name": "X", "total_gb": 24, "free_gb": 5}],
                                          "ram_total_gb": 62, "ram_free_gb": 10})
    c = TestClient(app)
    sys = c.get("/v1/system").json()
    assert sys["gpus"][0]["name"] == "X" and sys["ram_free_gb"] == 10


def test_system_endpoint_filters_to_active_gpu():
    from fastapi.testclient import TestClient

    two_gpus = lambda: {
        "gpus": [
            {"index": 0, "name": "A", "total_gb": 24, "free_gb": 5},
            {"index": 1, "name": "B", "total_gb": 24, "free_gb": 4},
        ],
        "ram_total_gb": 62, "ram_free_gb": 10,
    }
    app = create_app(StubPipeline(), "m", family="qwen_image21",
                     system_info=two_gpus, active_gpu=0)
    c = TestClient(app)
    shown = c.get("/v1/system").json()["gpus"]
    assert [g["index"] for g in shown] == [0]  # only the card the engine uses


def test_unknown_job_404(client):
    c, _ = client
    assert c.get("/v1/images/jobs/nope").status_code == 404


def test_job_image_download(client):
    c, _ = client
    job_id = c.post("/v1/images/jobs", json={"prompt": "download me"}).json()["job_id"]
    for _ in range(100):
        st = c.get(f"/v1/images/jobs/{job_id}").json()
        if st["status"] == "succeeded":
            break
        time.sleep(0.02)
    r = c.get(f"/v1/images/jobs/{job_id}/download")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert "attachment" in r.headers["content-disposition"]
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"  # PNG magic


def test_failed_job_surfaces_error():
    from fastapi.testclient import TestClient

    class FailPipeline:
        family = "qwen_image21"

        def generate(self, prompt, **kwargs):
            raise RuntimeError("boom: cuda out of memory")

    app = create_app(FailPipeline(), "m", family="qwen_image21")
    c = TestClient(app)
    job_id = c.post("/v1/images/jobs", json={"prompt": "x"}).json()["job_id"]
    for _ in range(200):
        st = c.get(f"/v1/images/jobs/{job_id}").json()
        if st["status"] == "failed":
            break
        time.sleep(0.02)
    assert st["status"] == "failed"
    assert "boom: cuda out of memory" in st["error"]


def test_dashboard_stream_sse(client):
    c, _ = client
    with c.stream("GET", "/dashboard/stream") as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        first = next(resp.iter_text())
        assert "event: state" in first
        # the state payload carries all three datasets the dashboard needs
        data = json.loads(first.split("data: ", 1)[1].split("\n")[0])
        assert {"health", "system", "jobs"} <= set(data)


def test_job_reports_progress():
    from fastapi.testclient import TestClient

    app = create_app(StubPipeline(), "m", family="qwen_image21")
    c = TestClient(app)
    job_id = c.post("/v1/images/jobs", json={"prompt": "x", "steps": 7}).json()["job_id"]
    for _ in range(100):
        st = c.get(f"/v1/images/jobs/{job_id}").json()
        if st["status"] == "succeeded":
            break
        time.sleep(0.02)
    assert st["status"] == "succeeded"
    assert st["progress"] == {"phase": "denoising", "step": 0, "total": 7}
