"""A/B harness: prove an opt-in lossy path doesn't visibly change the image.

The speed flags --te-quant q8 (quantized text encoder) and --compile-transformer
(real-arithmetic RoPE + torch.compile) are ULP-to-lossy vs the bit-exact bf16
default, so they need a quality gate: same seed, same prompt, is the image the
same to within an invisible margin?

Two commands so a single process holds only one pipeline (the box is RAM-bound
by a co-tenant):

    # generate with a config, save the raw tensor
    python -m darlun.tools.bench_ab gen --model-dir models/... --gpu 1 \
        --out ref.pt --seed 1234 --prompt "a red banana"
    python -m darlun.tools.bench_ab gen ... --out cand.pt --te-quant q8 ...

    # compare the two tensors (no model, no GPU)
    python -m darlun.tools.bench_ab cmp ref.pt cand.pt

Reports max/mean abs diff and PSNR over the [-1,1] image. A perceptually-clean
image is typically PSNR > 35 dB with only texture-level drift; the gate value is
left to the operator to judge from the number + the saved PNGs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch


def _gen(args) -> None:
    from darlun.engine.qwen_image21_pipeline import DarlunQwenImage21Pipeline

    device = f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    pipe = DarlunQwenImage21Pipeline.from_pretrained(
        str(args.model_dir),
        device=device,
        vram_budget_gb=args.vram_budget_gb,
        ram_budget_gb=args.ram_budget_gb,
        stream=not args.no_stream,
        compile=args.compile,
        compile_transformer=args.compile_transformer,
        te_quant=args.te_quant,
    )
    img = pipe.generate(
        args.prompt,
        height=args.size,
        width=args.size,
        num_inference_steps=args.steps,
        seed=args.seed,
        true_cfg_scale=args.cfg_scale,
        negative_prompt=args.negative_prompt or None,
        output_type="pt",
    )
    torch.save({"image": img.cpu(), "seed": args.seed, "prompt": args.prompt, "size": args.size}, args.out)
    print(f"wrote {args.out} shape={tuple(img.shape)}")


def _psnr(ref: torch.Tensor, got: torch.Tensor) -> float:
    mse = torch.mean((ref.double() - got.double()) ** 2).item()
    if mse == 0:
        return float("inf")
    # peak-to-peak range is 2.0 for the [-1,1] image
    return 10.0 * math.log10((2.0**2) / mse)


def _cmp(args) -> None:
    a = torch.load(args.a, map_location="cpu")
    b = torch.load(args.b, map_location="cpu")
    if a["seed"] != b["seed"] or a["prompt"] != b["prompt"]:
        raise SystemExit(f"config mismatch: {a['seed']!r}/{a['prompt']!r} vs {b['seed']!r}/{b['prompt']!r}")
    x, y = a["image"].float(), b["image"].float()
    if x.shape != y.shape:
        raise SystemExit(f"shape mismatch {tuple(x.shape)} vs {tuple(y.shape)}")
    d = (x - y).abs()
    print(f"max_abs = {d.max().item():.4e}")
    print(f"mean_abs = {d.mean().item():.4e}")
    print(f"PSNR = {_psnr(x, y):.2f} dB")
    print(f"differing = {int((d > 0).sum())}/{d.numel()} ({100 * float((d > 0).float().mean()):.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser(description="A/B compare a lossy speed flag vs the bf16 baseline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate one image with a config, save the tensor")
    g.add_argument("--model-dir", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--prompt", default="a red apple on a wooden table")
    g.add_argument("--negative-prompt", default=None)
    g.add_argument("--seed", type=int, default=1234)
    g.add_argument("--size", type=int, default=1024)
    g.add_argument("--steps", type=int, default=8)
    g.add_argument("--cfg-scale", type=float, default=1.0)
    g.add_argument("--gpu", type=int, default=0)
    g.add_argument("--vram-budget-gb", type=float, default=20.0)
    g.add_argument("--ram-budget-gb", type=float, default=18.0)
    g.add_argument("--no-stream", action="store_true")
    g.add_argument("--compile", action="store_true")
    g.add_argument("--compile-transformer", action="store_true")
    g.add_argument("--te-quant", choices=["bf16", "q8"], default="bf16")
    g.set_defaults(fn=_gen)

    c = sub.add_parser("cmp", help="compare two saved tensors")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=_cmp)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
