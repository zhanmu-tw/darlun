"""darlun-server — the drop-in generation server entry point (DESIGN.md §6).

Loads a model directory (auto-detects family: Qwen-Image-2.1 vs legacy
Qwen-Image), streams it within budgets, and serves the OpenAI-compatible API.

    darlun-server --model-dir models/qwen-image-2.1-q4 --gpu 0 --port 8080
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import os
import time
from pathlib import Path

logger = logging.getLogger("darlun.server")


def _configure_cuda_allocator() -> None:
    """expandable_segments reduces allocator fragmentation under the streaming
    load (many small block allocations across denoise steps)."""
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def _detect_family(model_dir: Path) -> str:
    cfg_path = model_dir / "transformer" / "config.json"
    if not cfg_path.exists():
        raise SystemExit(f"not a model directory (no transformer/config.json): {model_dir}")
    cls = json.loads(cfg_path.read_text()).get("_class_name", "")
    if "Flux3Transformer" in cls or "Flux3" in cls:
        return "flux3"
    if "QwenImage21" in cls:
        return "qwen_image21"
    if "QwenImage" in cls:
        return "qwen_image"
    raise SystemExit(f"unknown transformer class: {cls}")


_DTYPE_MAP = {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}


def _system_info():
    from darlun.setup import detect_hardware

    return detect_hardware()


def _benchmark(pipeline, *, gpu: int, size: int, steps: int | None,
               cfg_scale: float | None, negative_prompt: str | None,
               warmup: bool = False) -> dict:
    """Run one generation and report phase timings + GPU co-tenant status.

    This is Phase 0 of the perf plan: an honest "where does the time go" split
    (encode/denoise/decode) that flags contaminated timings up front.
    """
    from darlun.engine.runtime.profiling import PhaseTimer, co_tenant, scan_gpus

    gpus = scan_gpus()
    target = next((g for g in gpus if g.index == gpu), None)
    freest = max(gpus, key=lambda g: g.free_gb) if gpus else None

    timer = PhaseTimer()
    kwargs = {
        "prompt": "a red apple on a wooden table, studio lighting",
        "height": size,
        "width": size,
        "output_type": "pil",
        "progress_cb": timer,
    }
    if steps is not None:
        kwargs["num_inference_steps"] = steps
    if cfg_scale is not None:
        kwargs["true_cfg_scale"] = cfg_scale
    if negative_prompt is not None:
        kwargs["negative_prompt"] = negative_prompt

    if warmup:
        # torch.compile is lazy: the first call compiles. Warm up so the timed
        # run measures steady-state (compiled) throughput, not compile time.
        logger.info("--compile: running a warm-up generation to compile the graphs")
        pipeline.generate(**kwargs)

    timer = PhaseTimer()  # fresh timer for the timed run
    kwargs["progress_cb"] = timer
    t0 = time.perf_counter()
    pipeline.generate(**kwargs)
    wall = time.perf_counter() - t0
    phases = timer.finish()

    return {
        "wall_s": round(wall, 2),
        "phases": {k: round(v, 2) for k, v in phases.items()},
        "gpu": {
            "index": gpu,
            "free_gb": round(target.free_gb, 2) if target else None,
            "clean": target.clean if target else None,
        },
        "freest_gpu": freest.index if freest else None,
        "co_tenant": co_tenant(target) if target else [],
    }


def _print_benchmark(result: dict) -> None:
    print("\n=== Darlun benchmark ===")
    print(f"wall-clock: {result['wall_s']}s")
    total = sum(result["phases"].values()) or 1.0
    for phase, secs in result["phases"].items():
        print(f"  {phase:<10} {secs:>6.2f}s  ({100 * secs / total:4.1f}%)")
    g = result["gpu"]
    if g["clean"]:
        print(f"GPU {g['index']}: clean ({g['free_gb']} GB free) — timings uncontaminated")
    elif g["clean"] is False:
        procs = ", ".join(f"{p['name']}({p['mem_gb']:.1f} GB)" for p in result["co_tenant"]) or "unknown"
        print(f"GPU {g['index']}: BUSY ({g['free_gb']} GB free; co-tenant: {procs})")
        print(f"  -> timings are CONTAMINATED; re-run on GPU {result['freest_gpu']} (freest) for honest numbers")
    else:
        print("GPU: nvidia-smi unavailable (CPU run?)")
    print("===========================\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="darlun-server", description="Darlun image generation server")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dtype", default="bfloat16", choices=list(_DTYPE_MAP))
    parser.add_argument("--vram-budget-gb", type=float, default=8.0)
    parser.add_argument("--ram-budget-gb", type=float, default=8.0)
    parser.add_argument("--no-stream", action="store_true", help="load fully resident (big-GPU path)")
    parser.add_argument("--steps", type=int, default=None, help="default denoise steps")
    parser.add_argument("--cfg-scale", type=float, default=None, help="default true-CFG scale")
    parser.add_argument("--negative-prompt", default=None, help="default negative prompt (a single space enables true CFG)")
    parser.add_argument("--max-size", type=int, default=1024, help="max output dimension in px (decode memory scales with resolution^2)")
    parser.add_argument("--profile", action="store_true", help="run one benchmark generation, report phase timings + co-tenant status, then exit")
    parser.add_argument("--profile-size", type=int, default=1024, help="benchmark image size (px)")
    parser.add_argument("--profile-steps", type=int, default=None, help="benchmark denoise steps (default: model default)")
    parser.add_argument("--profile-out", type=Path, default=None, help="write benchmark JSON to this path")
    parser.add_argument("--compile", action="store_true", help="torch.compile the VAE decode (opt-in, ULP-level approximation, faster)")
    parser.add_argument("--compile-transformer", action="store_true", help="torch.compile the transformer too (real-arithmetic RoPE; experimental)")
    parser.add_argument("--te-quant", choices=["bf16", "q8"], default="bf16", help="text encoder precision: bf16 (default, bit-exact) or q8 (Q8_0 GGUF — halves bytes streamed off NVMe; requires a converted model-q8.gguf)")
    parser.add_argument("--no-prewarm-te", dest="prewarm_te", action="store_false", default=True, help="don't read the text encoder into the page cache at startup (by default the first image is warmed when free RAM clearly covers the encoder + headroom, so it encodes in ~3s instead of a cold ~8.5s read)")
    parser.add_argument("--te-prewarm-headroom-gb", type=float, default=6.0, help="free RAM to keep spare when deciding whether to pre-warm the text encoder (co-tenant safety margin)")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(name)s %(levelname)s %(message)s")

    import torch

    from darlun.server.app import create_app

    _configure_cuda_allocator()
    family = _detect_family(args.model_dir)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    if device != "cpu" and args.gpu >= torch.cuda.device_count():
        raise SystemExit(f"cuda:{args.gpu} not available ({torch.cuda.device_count()} devices)")
    dtype = getattr(torch, _DTYPE_MAP[args.dtype])

    logger.info("loading %s from %s (family=%s device=%s stream=%s)",
                args.model_dir, family, args.model_dir, device, not args.no_stream)

    if family == "qwen_image21":
        from darlun.engine.qwen_image21_pipeline import DarlunQwenImage21Pipeline

        pipeline = DarlunQwenImage21Pipeline.from_pretrained(
            str(args.model_dir),
            device=device, dtype=dtype,
            vram_budget_gb=args.vram_budget_gb, ram_budget_gb=args.ram_budget_gb,
            stream=not args.no_stream,
            compile=args.compile,
            compile_transformer=args.compile_transformer,
            te_quant=args.te_quant,
            prewarm_te=args.prewarm_te,
            te_prewarm_headroom_gb=args.te_prewarm_headroom_gb,
        )
    elif family == "flux3":
        from darlun.engine.flux3_pipeline import DarlunFlux3Pipeline

        pipeline = DarlunFlux3Pipeline.from_pretrained(
            str(args.model_dir),
            device=device, dtype=dtype,
            vram_budget_gb=args.vram_budget_gb, ram_budget_gb=args.ram_budget_gb,
            stream=not args.no_stream,
        )
    else:
        from darlun.engine.qwen_image_pipeline import DarlunQwenImagePipeline

        pipeline = DarlunQwenImagePipeline.from_pretrained(
            str(args.model_dir),
            device=device, dtype=dtype,
            vram_budget_gb=args.vram_budget_gb, ram_budget_gb=args.ram_budget_gb,
            stream=not args.no_stream,
        )

    defaults = {}
    if args.steps is not None:
        defaults["default_steps"] = args.steps
    if args.cfg_scale is not None:
        defaults["default_cfg"] = args.cfg_scale
    if args.negative_prompt is not None:
        defaults["default_negative_prompt"] = args.negative_prompt

    if args.profile:
        result = _benchmark(pipeline, gpu=args.gpu, size=args.profile_size,
                            steps=args.profile_steps, cfg_scale=args.cfg_scale,
                            negative_prompt=args.negative_prompt,
                            warmup=args.compile or args.compile_transformer)
        _print_benchmark(result)
        if args.profile_out:
            args.profile_out.write_text(json.dumps(result, indent=2))
            logger.info("benchmark JSON written to %s", args.profile_out)
        return 0

    app = create_app(pipeline, model_name=args.model_dir.name, family=family,
                     system_info=_system_info, model_dir=args.model_dir,
                     active_gpu=args.gpu, max_dimension=args.max_size, **defaults)

    import uvicorn

    logger.info("serving on http://%s:%d", args.host, args.port)
    # graceful shutdown waits at most 2s (the dashboard's SSE stream is
    # long-lived; the timeout lets Ctrl-C exit promptly, and the cancellation
    # is swallowed cleanly by _SuppressCancelledMiddleware)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level,
                timeout_graceful_shutdown=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())