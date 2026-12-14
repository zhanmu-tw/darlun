"""Pipeline protocol + phase timing (spec §3/§9) with a dummy engine."""

import io
import json
import time

import pytest

torch = pytest.importorskip("torch")

from PIL import Image

from darlun.engine.cache import EmbeddingCache
from darlun.engine.metrics import Metrics
from darlun.engine.pipeline import GenerationResult, Pipeline, generate_timed


class Dummy:
    name = "dummy"
    steps_default = 4
    max_steps = 8

    def __init__(self):
        self.encodes = 0

    def encode(self, prompt, **kw):
        self.encodes += 1
        return (torch.randn(1, 16, 8),)

    def denoise(self, embeds, *, seed, steps, width, height, step_cb=None):
        x = embeds[0]
        for i in range(steps):
            t0 = time.perf_counter()
            x = x + seed * 0.001 + i
            if step_cb:
                step_cb(i, time.perf_counter() - t0)
        return (x,)

    def decode(self, latents):
        return Image.new("RGB", (8, 8), (120, 30, 200))


def test_dummy_satisfies_protocol():
    assert isinstance(Dummy(), Pipeline)


def test_phase_timing_structure():
    res = generate_timed(Dummy(), "cat", seed=1, steps=4, width=64, height=64)
    assert isinstance(res, GenerationResult)
    assert len(res.per_step_s) == 4
    assert res.encode_s >= 0 and res.denoise_s > 0 and res.decode_s >= 0
    assert res.total_s >= res.encode_s + res.decode_s
    assert res.seed == 1 and res.steps == 4
    assert isinstance(res.image, Image.Image)


def test_headline_has_spec_fields():
    res = generate_timed(Dummy(), "cat", seed=1)
    h = res.headline()
    for field in ("time_to_first_pixel", "time_to_final_image", "steps",
                  "per_step_s", "seed", "size", "cache_hit", "vram_peak_mb"):
        assert field in h, field


def test_steps_over_cap_rejected():
    with pytest.raises(ValueError, match="exceeds max"):
        generate_timed(Dummy(), "cat", seed=1, steps=9)


def test_default_steps_from_pipeline():
    res = generate_timed(Dummy(), "cat", seed=1)
    assert res.steps == 4


def test_cache_skips_second_encode():
    pipe = Dummy()
    cache = EmbeddingCache()
    kw = dict(seed=1, steps=2, width=64, height=64)
    r1 = generate_timed(pipe, "same prompt", cache=cache, **kw)
    r2 = generate_timed(pipe, "same prompt", cache=cache, **kw)
    assert pipe.encodes == 1
    assert r1.cache_hit is False and r2.cache_hit is True
    assert cache.stats()["entries"] == 1
    assert cache.stats()["hit_rate"] == 0.5


def test_cache_key_is_prompt_scoped():
    pipe = Dummy()
    cache = EmbeddingCache()
    kw = dict(seed=1, steps=1, width=64, height=64)
    generate_timed(pipe, "prompt A", cache=cache, **kw)
    generate_timed(pipe, "prompt B", cache=cache, **kw)
    assert pipe.encodes == 2
    assert cache.stats()["entries"] == 2


def test_metrics_generation_line():
    s = io.StringIO()
    m = Metrics(stream=s)
    generate_timed(Dummy(), "cat", seed=7, steps=2, width=64, height=64, metrics=m)
    lines = [json.loads(x) for x in s.getvalue().splitlines()]
    gen = [x for x in lines if x["event"] == "generation"]
    assert len(gen) == 1
    g = gen[0]
    assert g["seed"] == 7
    assert g["steps"] == 2
    assert g["size"] == "64x64"
    assert "time_to_final_image" in g
    assert "host_rss_mb" in g          # filled by the watchdog-side reader
    assert g["pcie_mb_per_step"] == 0.0  # structural zero (weights resident)