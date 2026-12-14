"""SDXL-Lightning end-to-end on real hardware — the M2 exit criterion.

Proves on owl GPU1 (sm_86):
  1. the engine loads + generates a real 1024² image (4 steps, guidance-free)
  2. determinism: same seed + prompt → identical PNG bytes (spec §2)
  3. the embedding cache skips the second encode (spec §7.5)
  4. host RSS stays inside the steady budget after load (spec §2)
  5. latency lands in the measured range (M2 criterion: p50 ≤ ~1s)

Weights come from the HF cache (the M0 spike / first-run download populate
it); the test skips — not fails — when they're absent.
"""

import io

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

PROMPT = "a purple cat wearing a tiny top hat, studio photo"


def _sm86_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA on this host")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 6):
        pytest.skip(f"spec targets sm_86 (3090); got {cap}")


def _weights_missing() -> list[str]:
    from huggingface_hub import try_to_load_from_cache
    from darlun.catalog import load_catalog
    from darlun.engine.download import resolve_sources

    entry = load_catalog()["models"]["sdxl-lightning"]
    return [f"{s.repo}/{s.filename}" for s in resolve_sources(entry, "fp16")
            if try_to_load_from_cache(s.repo, s.filename) is None]


@pytest.fixture(scope="module")
def pipe():
    _sm86_or_skip()
    missing = _weights_missing()
    if missing:
        pytest.skip(f"{len(missing)} weight files not cached yet "
                    f"(e.g. {missing[0]}); run the download first")
    from darlun.engine.models.sdxl.pipeline import SdxlLightningPipeline
    p = SdxlLightningPipeline(device="cuda", verify=False)
    # load-phase anon must be inside the transient budget (VmRSS is
    # informational — it counts reclaimable file-cache, not the heap)
    from darlun.engine.watchdog import DEFAULT_LOAD_LIMIT_MB, read_rss_mb
    rss = read_rss_mb()
    assert rss["rssanon"] <= DEFAULT_LOAD_LIMIT_MB, (
        f"load left anon RSS at {rss['rssanon']}MB (>2GB transient); "
        f"VmRSS {rss['vmrss']}MB (informational)")
    return p


def test_generation_determinism_and_cache(pipe):
    from darlun.engine.pipeline import generate_timed

    kw = dict(seed=42, steps=4, width=1024, height=1024)
    r1 = generate_timed(pipe, PROMPT, **kw)
    assert r1.image.size == (1024, 1024)
    assert r1.cache_hit is False

    r2 = generate_timed(pipe, PROMPT, **kw)
    assert r2.cache_hit is True          # embedding cache skipped the encode

    b1, b2 = io.BytesIO(), io.BytesIO()
    r1.image.save(b1, format="PNG")
    r2.image.save(b2, format="PNG")
    if b1.getvalue() != b2.getvalue():
        import numpy as np
        d = np.abs(np.array(r1.image).astype(int) - np.array(r2.image).astype(int))
        pytest.fail(f"same seed+prompt must give identical pixels: "
                    f"{(d > 0).sum()} pixels differ, max diff {d.max()}")

    # different seed → different image (sanity: the seed actually drives noise)
    r3 = generate_timed(pipe, PROMPT, **{**kw, "seed": 43})
    b3 = io.BytesIO()
    r3.image.save(b3, format="PNG")
    assert b3.getvalue() != b1.getvalue()


def test_steady_state_rss_budget(pipe):
    """Operator decision 2026-12-14 (revised post-containerization): RssAnon
    ≤ 2GB hard ceiling — the unreclaimable heap is what threatens the LLM
    co-tenant — *and* the zero-growth-after-warmup guarantee: flat anon across
    generations is what actually protects the co-tenant from OOM, not the
    absolute number. VmRSS counts reclaimable page-cache (weight mmap, lib
    mappings) and is informational only; it must not gate the budget."""
    from darlun.engine.pipeline import generate_timed
    from darlun.engine.watchdog import DEFAULT_LIMIT_MB, read_rss_mb

    kw = dict(seed=42, steps=4, width=1024, height=1024)
    generate_timed(pipe, PROMPT, **kw)   # warmup: one-time cuBLAS/cuDNN allocs
    rss_warm = read_rss_mb()
    generate_timed(pipe, PROMPT, **kw)   # steady-state generation
    rss_steady = read_rss_mb()

    assert rss_steady["rssanon"] <= DEFAULT_LIMIT_MB, (
        f"steady anon RSS {rss_steady['rssanon']}MB > {DEFAULT_LIMIT_MB}MB "
        f"ceiling (VmRSS {rss_steady['vmrss']}MB, informational)")
    growth = rss_steady["rssanon"] - rss_warm["rssanon"]
    assert growth <= 64, (
        f"zero-growth violation: anon RSS grew {growth}MB between consecutive "
        f"generations ({rss_warm['rssanon']}MB → {rss_steady['rssanon']}MB)")


def test_latency_reported(pipe):
    """M2 criterion: p50 ≤ ~1s for 1024²/4-step on a 3090. Hard-fail only on
    pathological regressions (>3s); the measured p50 goes to the metrics
    stream for the FLASH-PLAN record."""
    import time
    from darlun.engine.pipeline import generate_timed

    timings = []
    for seed in (1, 2, 3):
        t0 = time.perf_counter()
        generate_timed(pipe, PROMPT, seed=seed, steps=4, width=1024, height=1024)
        timings.append(time.perf_counter() - t0)
    p50 = sorted(timings)[len(timings) // 2]
    assert p50 < 3.0, f"p50 {p50:.2f}s — pathological (spec ceiling 3s)"
    # the number itself is the deliverable: surface it in the test output
    print(f"\n[sdxl-e2e] p50={p50:.3f}s runs={[round(t, 3) for t in timings]}")