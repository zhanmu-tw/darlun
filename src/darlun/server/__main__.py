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
    if "QwenImage21" in cls:
        return "qwen_image21"
    if "QwenImage" in cls:
        return "qwen_image"
    raise SystemExit(f"unknown transformer class: {cls}")


_DTYPE_MAP = {"bfloat16": "bfloat16", "float16": "float16", "float32": "float32"}


def _system_info():
    from darlun.setup import detect_hardware

    return detect_hardware()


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