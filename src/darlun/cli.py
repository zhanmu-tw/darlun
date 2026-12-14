"""DARLUN CLI — spec §8.

    darlun "a purple cat wearing a tiny top hat"
      --model flux-schnell|sdxl-lightning|sana
      --quality draft|fast|high        (default: high)
      --steps N                        (default: $DARLUN_STEPS or 8; capped at 8)
      --seed N
      --width/--height                 (default 1024x1024, multiples of 64)
      --out path.png
      --api                            (run HTTP server instead)

    darlun serve [--host H] [--port P] [--model M] [--variant V]
                                       (readable alias for `darlun --api`; the
                                       container entrypoint uses this)

Startup is lean by design: argparse here, torch only inside the run path
(cold-start latency + unit tests without a GPU). ``flash`` is an alias of
``darlun`` (the app is DARLUN; both entry points call this main).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

from .engine.budget import SIZE_MULTIPLE, is_valid_size
from .engine.config import MAX_STEPS, default_steps
from .engine.prompt import enhance_prompt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="darlun",
        description="DARLUN — single-GPU text-to-image engine for latency (sub-3s, "
                    "zero host-RAM tolerance). Spec: FLASH-PLAN.md.",
    )
    p.add_argument("prompt", nargs="*",
                   help="text prompt (words are joined); not needed for --api/serve")
    p.add_argument("--model", choices=["auto", "flux-schnell", "sdxl-lightning", "sana"],
                   default=os.environ.get("DARLUN_MODEL", "auto"),
                   help="engine model ($DARLUN_MODEL; default auto = from --quality)")
    p.add_argument("--quality", choices=["draft", "fast", "high"],
                   default=os.environ.get("DARLUN_QUALITY", "high"),
                   help="quality tier → model mapping ($DARLUN_QUALITY; default high)")
    p.add_argument("--steps", type=int, default=default_steps(),
                   help=f"denoise steps (default: $DARLUN_STEPS or 8; capped at {MAX_STEPS})")
    p.add_argument("--seed", type=int, default=None,
                   help="seed (omitted → random; same seed+prompt = same image)")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--out", type=str, default=None,
                   help="output PNG path (default: darlun-<timestamp>.png)")
    p.add_argument("--api", action="store_true", help="run the HTTP server instead of generating")
    p.add_argument("--host", default=os.environ.get("DARLUN_HOST", "127.0.0.1"),
                   help="server bind host ($DARLUN_HOST; --api)")
    p.add_argument("--port", type=int, default=int(os.environ.get("DARLUN_PORT", "8080")),
                   help="server port ($DARLUN_PORT; --api)")
    p.add_argument("--device", type=str, default=None,
                   help="torch device (default: cuda:0 of what CUDA_VISIBLE_DEVICES exposes)")
    p.add_argument("--variant", default=os.environ.get("DARLUN_VARIANT") or None,
                   help="weight variant ($DARLUN_VARIANT; e.g. q8/q4/fp16; catalog default)")
    p.add_argument("--metrics", type=str, default=os.environ.get("DARLUN_METRICS"),
                   help="JSONL metrics file ($DARLUN_METRICS; spec §9); default: darlun-metrics.jsonl in cwd")
    p.add_argument("--verbose", action="store_true")
    return p


def resolve_model(args) -> tuple[str, dict]:
    """(model_name, catalog_entry) from --model/--quality via the catalog."""
    from .catalog import load_catalog

    cat = load_catalog()
    if args.model != "auto":
        name = args.model
    else:
        name = cat["quality_map"][args.quality]
    if name not in cat["models"]:
        raise SystemExit(f"unknown model {name!r} (catalog: {sorted(cat['models'])})")
    return name, cat["models"][name]


def validate(args, model_name: str, entry: dict) -> None:
    if args.steps is not None and (args.steps < 1 or args.steps > MAX_STEPS):
        raise SystemExit(f"--steps must be 1..{MAX_STEPS} (spec §4: >8 breaks the "
                         f"latency budget; model default is {entry.get('steps', 4)})")
    if not is_valid_size(args.width, args.height):
        raise SystemExit(f"--width/--height must be positive multiples of {SIZE_MULTIPLE} "
                         f"(got {args.width}x{args.height})")


def _default_out() -> str:
    return f"darlun-{time.strftime('%Y%m%d-%H%M%S')}.png"


def run_generation(args) -> int:
    if not args.prompt:
        raise SystemExit("a prompt is required to generate (or run `darlun serve` / "
                         "`darlun --api` to start the HTTP server instead)")
    model_name, entry = resolve_model(args)
    validate(args, model_name, entry)
    steps = args.steps if args.steps is not None else entry.get("steps", 4)
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    out = Path(args.out) if args.out else Path(_default_out())
    prompt = enhance_prompt(" ".join(args.prompt))

    from .engine.metrics import Metrics
    from .engine.registry import get_pipeline
    from .engine.watchdog import RSSWatchdog

    metrics = Metrics(path=args.metrics or "darlun-metrics.jsonl")
    metrics.event("run_start", model=model_name, prompt=prompt, seed=seed,
                  steps=steps, width=args.width, height=args.height,
                  variant=args.variant, device=args.device)

    watchdog = RSSWatchdog(metrics=metrics)
    watchdog.start()
    watchdog.set_phase("loading")   # spec §2: ≤2GB transient during weight load
    try:
        pipe = get_pipeline(model_name, variant=args.variant, device=args.device)
    finally:
        watchdog.set_phase("steady")
    from .engine.pipeline import generate_timed

    result = generate_timed(pipe, prompt, seed=seed, steps=steps,
                            width=args.width, height=args.height, metrics=metrics)
    watchdog.stop()
    out.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(out)
    metrics.event("run_done", out=str(out), **result.headline())
    print(f"{out}  ({result.total_s:.2f}s, seed {seed}, {steps} steps, "
          f"model {model_name})", file=sys.stderr)
    return 0


def run_api(args) -> int:
    try:
        from .server.api import run_server
    except ImportError as e:
        raise SystemExit(f"HTTP server not built yet (M2): {e}")
    return run_server(host=args.host, port=args.port, model=args.model,
                      quality=args.quality, variant=args.variant, device=args.device,
                      metrics_path=args.metrics)


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    # `darlun serve [...]` is a readable alias for `darlun --api [...]` (the
    # container entrypoint / qengine-style invocation). A trailing prompt after
    # `serve` is harmlessly ignored — the server reads prompts from HTTP.
    if argv and argv[0] == "serve":
        argv = ["--api", *argv[1:]]
    args = build_parser().parse_args(argv)
    if args.api:
        return run_api(args)
    return run_generation(args)


if __name__ == "__main__":
    raise SystemExit(main())