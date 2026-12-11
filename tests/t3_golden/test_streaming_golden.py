"""T3 golden: real-weights streaming acceptance on GPU (owl M1, DESIGN.md §4.5).

Requires CUDA + the downloaded Qwen/Qwen-Image weights (``DARLUN_MODEL_DIR``).
Skipped otherwise, so the suite stays green on dev boxes.

Invariants tested (all with the same seed — placement must not move numerics):
1. RAM-cache vs pure-disk streaming: ``ram_budget_gb=2`` output is
   BIT-IDENTICAL to ``ram_budget_gb=0`` output
2. Reproducibility: a second ram=2 run is bit-identical to the first
3. Sanity: images are finite and non-degenerate

Env knobs: ``DARLUN_M1_STEPS`` (default 20), ``DARLUN_M1_SIZE`` (default 1024),
``DARLUN_M1_RAM_GB`` (default 2.0), ``DARLUN_RESULTS`` (PNG output dir, default
/tmp/darlun_m1_results).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from darlun.harness.compare import assert_bit_exact  # noqa: E402
from darlun.engine.qwen_image_pipeline import DarlunQwenImagePipeline  # noqa: E402

MODEL_DIR = Path(os.environ.get("DARLUN_MODEL_DIR", "/opt/darlun/models/Qwen-Image"))
STEPS = int(os.environ.get("DARLUN_M1_STEPS", "20"))
SIZE = int(os.environ.get("DARLUN_M1_SIZE", "1024"))
RAM_GB = float(os.environ.get("DARLUN_M1_RAM_GB", "2.0"))
RESULTS = Path(os.environ.get("DARLUN_RESULTS", "/tmp/darlun_m1_results"))
PROMPT = "a tiny orange cat sitting on a windowsill, soft morning light"


@pytest.fixture(scope="module")
def cuda_bf16():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA on this box")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("no bf16 support")
    free_mb = torch.cuda.mem_get_info()[0] // (1024 * 1024)
    if free_mb < 3500:
        pytest.skip(f"only {free_mb} MiB VRAM free; M1 streaming needs ~3.5 GB")
    return torch.device("cuda")


def _save_png(image, name: str):
    RESULTS.mkdir(parents=True, exist_ok=True)
    pil_images = DarlunQwenImagePipeline._to_pil(image)
    path = RESULTS / name
    pil_images[0].save(path)
    return path


def _generate(pipe, label: str):
    torch.cuda.empty_cache()
    t0 = time.monotonic()
    with torch.no_grad():
        image = pipe.generate(
            PROMPT, height=SIZE, width=SIZE,
            num_inference_steps=STEPS, true_cfg_scale=1.0, seed=42,
        )
    dt = time.monotonic() - t0
    print(f"\n[{label}] {dt:.1f}s for {STEPS} steps @ {SIZE}x{SIZE}")
    return image, dt


@pytest.mark.t3
def test_streaming_golden_invariants(cuda_bf16):
    if not (MODEL_DIR / "transformer" / "config.json").exists():
        pytest.skip(f"no real weights at {MODEL_DIR} (set DARLUN_MODEL_DIR)")

    common = dict(
        device=cuda_bf16, dtype=torch.bfloat16, stream=True, vram_budget_gb=4.0,
    )

    # run A: RAM cache tier active
    pipe_a = DarlunQwenImagePipeline.from_pretrained(
        str(MODEL_DIR), ram_budget_gb=RAM_GB, tokenizer=None, **common
    )
    image_a, dt_a = _generate(pipe_a, "A ram=2GB")
    del pipe_a
    torch.cuda.empty_cache()

    # run B: pure disk streaming (no RAM cache) — must be bit-identical
    pipe_b = DarlunQwenImagePipeline.from_pretrained(
        str(MODEL_DIR), ram_budget_gb=0.0, tokenizer=None, **common
    )
    image_b, dt_b = _generate(pipe_b, "B ram=0GB disk")
    del pipe_b
    torch.cuda.empty_cache()

    # run C: repeat of A — reproducibility
    pipe_c = DarlunQwenImagePipeline.from_pretrained(
        str(MODEL_DIR), ram_budget_gb=RAM_GB, tokenizer=None, **common
    )
    image_c, dt_c = _generate(pipe_c, "C repeat A")
    del pipe_c
    torch.cuda.empty_cache()

    assert_bit_exact({"A": image_a}, {"B": image_b}, context="T3 ram-tier invariant")
    assert_bit_exact({"A": image_a}, {"C": image_c}, context="T3 seed reproducibility")

    # sanity: finite, non-degenerate
    for name, img in (("A", image_a), ("B", image_b)):
        assert torch.isfinite(img).all(), f"run {name} produced non-finite pixels"
        std = img.float().std().item()
        assert std > 0.05, f"run {name} image degenerate (std={std:.4f})"

    _save_png(image_a, "m1_golden_A.png")
    _save_png(image_b, "m1_golden_B.png")
    print(
        f"\nT3 golden: A={dt_a:.1f}s B={dt_b:.1f}s C={dt_c:.1f}s | "
        f"images std A={image_a.float().std().item():.3f} | saved to {RESULTS}"
    )
