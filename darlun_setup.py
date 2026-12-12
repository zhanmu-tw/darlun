#!/usr/bin/env python3
"""Darlun guided setup (DESIGN.md §6.5) — the product entry point.

    ./darlun_setup.py                      # interactive: scan -> GPU -> quant -> download -> launch
    ./darlun_setup.py --check              # hardware report only
    ./darlun_setup.py --yes                # accept recommendations, skip prompts
    ./darlun_setup.py --model qwen-image-2.1-q4 --quant qwen-image-2.1-Q4_K_M.gguf --gpu 0

Runs with any Python >= 3.10 (stdlib + the repo deps). Idempotent: the
download resumes; a later run with --yes re-launches the server.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from darlun.setup import (
    HEADROOM,
    assess_requirements,
    detect_hardware,
    detect_nvme,
    download_flux3,
    download_model,
    get_model,
    is_model_downloaded,
    load_catalog,
    quant_fit_report,
    recommend_quant,
    requirements_summary,
    save_run_script,
)


def _ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val or default or ""


def _pick(prompt: str, options: list[str], default: int) -> int:
    for i, o in enumerate(options):
        print(f"  {i}: {o}")
    while True:
        try:
            v = _ask(prompt, str(default))
            i = int(v)
            if 0 <= i < len(options):
                return i
        except ValueError:
            pass
        print("  invalid choice", file=sys.stderr)


def _port_in_use(port: int, host: str = "0.0.0.0") -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def cmd_check(catalog) -> int:
    hw = detect_hardware()
    print("── Hardware ───────────────────────────────────────────────")
    if not hw.gpus:
        print("  no NVIDIA GPU detected (nvidia-smi unavailable) — CPU fallback")
    for g in hw.gpus:
        print(f"  {g.describe()}")
    if hw.processes:
        tenants = ", ".join(f"{p['name']} ({p['mem_gb']:.1f} GB)" for p in hw.processes)
        print(f"  GPU processes: {tenants}")
    print(f"  RAM: {hw.ram_total_gb:.0f} GB total · {hw.ram_free_gb:.1f} GB free")
    print(f"  Disk: {hw.disk_free_gb:.0f} GB free")
    print("── Models ────────────────────────────────────────────────")
    for m in catalog["models"]:
        if m.get("status") in ("ready", "engine-ready"):
            q = m.get("quants", [])
            tag = "" if m.get("status") == "ready" else " (preview)"
            print(f"  {m['id']}{tag}: {len(q)} quants, {q[0]['gb'] if q else '?'}-{q[-1]['gb'] if q else '?'} GB")

    # requirements for the primary model at its recommended quant — the info a
    # user needs before committing to a download (no prompts, read-only)
    best = hw.best_gpu()
    gpu_free = best.free_gb if best else 0.0
    nvme = detect_nvme()
    for m in catalog["models"]:
        if m.get("status") != "ready":
            continue
        quant, _ = recommend_quant(m, gpu_free, hw.ram_free_gb)
        if quant is None:
            continue
        a = assess_requirements(m, quant, hw, nvme=nvme)
        print(f"\n{m['display']} — recommended {quant['file']} ({quant['gb']} GB)")
        print(requirements_summary(a))
        break
    return 0


def cmd_setup(args, catalog) -> int:
    hw = detect_hardware()
    if not hw.gpus:
        print("⚠ no GPU found — the server will run on CPU (slow, but works for smoke tests).", file=sys.stderr)
        gpu_idx = None
    elif args.gpu is not None:
        # honor an explicit --gpu (it must be a real device — scoring the gate
        # against some other GPU would let a full card slip through)
        if not any(g.index == args.gpu for g in hw.gpus):
            print(f"GPU {args.gpu} not found (available: "
                  f"{', '.join(str(g.index) for g in hw.gpus)})", file=sys.stderr)
            return 1
        gpu_idx = args.gpu
    else:
        for g in hw.gpus:
            print(g.describe())
        best = hw.best_gpu()
        default_idx = best.index if best else 0
        if args.yes:
            gpu_idx = default_idx
        else:
            gpu_idx = _pick("Use which GPU?", [f"GPU {g.index} ({g.name})" for g in hw.gpus], default_idx)

    gpu_free = hw.gpus[gpu_idx].free_gb if gpu_idx is not None else 0.0
    ram_free = hw.ram_free_gb
    if gpu_idx is not None:
        print(f"Using {hw.gpus[gpu_idx].describe()}")

    # model selection — "ready" models are the primary recommendations; an
    # "engine-ready" model (ported + golden-verified on the core modules but not
    # yet end-to-end) is selectable with a preview tag.
    ready = [m for m in catalog["models"] if m.get("status") == "ready"]
    selectable = [m for m in catalog["models"] if m.get("status") in ("ready", "engine-ready")]
    model = None
    if args.model:
        model = get_model(catalog, args.model)
    elif args.yes:
        model = ready[0]  # first catalog entry is the primary recommendation
    else:
        print("\n── Model ────────────────────────────────────────────────")
        options = []
        for m in selectable:
            qs = m.get("quants", [])
            rng = f"{qs[-1]['gb']:.1f}-{qs[0]['gb']:.1f} GB" if qs else "?"
            tag = "" if m.get("status") == "ready" else " · preview (not end-to-end golden)"
            options.append(f"{m['display']} — {m.get('summary', '')} · {len(qs)} quants ({rng}){tag}")
        model = selectable[_pick("Model", options, 0)]

    # quant selection — the ladder IS the chooser; the recommendation is the
    # default index. Enter = recommended, or type an index to pick a quant.
    quants = model.get("quants", [])
    if args.quant:
        quant = next((q for q in quants if q["file"] == args.quant), None)
        if quant is None:
            print(f"unknown quant {args.quant} for {model['id']}", file=sys.stderr)
            return 1
    else:
        quant, reason = recommend_quant(model, gpu_free, ram_free)
        if quant is None:
            print(f"no quant available for {model['id']}", file=sys.stderr)
            return 1
        if not args.yes:
            rows = quant_fit_report(model, gpu_free, ram_free, recommended=quant)
            print(f"\n── Quantization — {model['display']} (GPU {gpu_free:.1f} GB free · RAM {ram_free:.1f} GB free) ──")
            for i, row in enumerate(rows):
                marker = "→" if row["recommended"] else " "
                print(f"  {i}: {marker} {row['file']:<42} {row['gb']:>5.1f} GB  {row['reason']}")
            if not any(r["fits"] for r in rows):
                print(f"  note: nothing fits with {HEADROOM:.0%} headroom — the smallest streams from disk (slower)")
            rec_idx = next(i for i, r in enumerate(rows) if r["recommended"])
            choice = _ask(f"Choose a quant [Enter = {quant['file']}]", str(rec_idx))
            try:
                idx = int(choice)
                if 0 <= idx < len(quants):
                    quant = quants[idx]
                else:
                    print(f"  invalid index {idx}, using recommended {quant['file']}", file=sys.stderr)
            except ValueError:
                pass  # Enter (or non-numeric) -> keep the recommendation

    # requirements gate — BEFORE downloading, so we never fetch 15+ GB for
    # hardware that cannot run it. Hard floors block; fast-path shortfalls warn.
    models_dir = Path(__file__).resolve().parent / "models"
    nvme = detect_nvme(models_dir)
    assessment = assess_requirements(model, quant, hw, nvme=nvme,
                                     gpu_free_gb=gpu_free, gpu_index=gpu_idx)
    print()
    print(requirements_summary(assessment))
    if not assessment.can_run:
        if not args.force:
            print(
                "\n✖ Cannot continue: hardware is below the minimum for this model.\n"
                "  Free up VRAM/RAM/disk, pick a smaller quant, or re-run with --force to proceed anyway.",
                file=sys.stderr,
            )
            return 2
        print("  (--force: proceeding despite unmet minimum requirements)", file=sys.stderr)

    # download (skipped with a note when the files are already on disk)
    target = Path(__file__).resolve().parent / "models" / model["id"]
    if is_model_downloaded(model, quant, target):
        print(f"── Model already downloaded at {target}")
    else:
        print(f"── Download ── {model['display']} → {target}")
        if model.get("family") == "flux3":
            print(f"  checkpoint: {model['sources']['checkpoint']} (gated — FLUX.3 Kommunity License)")
            print("  requires `huggingface-cli login` with a token that has accepted the license")
        else:
            print(f"  transformer: {quant['file']} ({quant['gb']:.1f} GB) from {model['sources']['transformer']}")
            print(f"  + text_encoder/vae/processor/scheduler from {model['sources']['text_encoder']}")
        if not args.yes and _ask("Download now?", "y").lower() not in ("y", "yes", ""):
            print("skipping download (re-run to download).")
        else:
            if model.get("family") == "flux3":
                download_flux3(model, target)
            else:
                download_model(model, quant, target)
            # huggingface_hub renders live progress bars; on completion it can
            # leave the cursor on a half-cleared line, so the interface/port
            # prompts printed next would overlap the bar. Force a fresh line.
            sys.stdout.write("\n")
            sys.stdout.flush()

    # launch
    if args.no_launch:
        return 0

    # interface + port (prompted: the default port may be taken — e.g. strata
    # on 8080 — and local-only users want 127.0.0.1)
    if not args.yes and (not args.host or not args.port):
        print("\n── Interface ────────────────────────────────────────────")
    if args.host:
        host = args.host
    elif args.yes:
        host = "0.0.0.0"
    else:
        host = _ask("Bind interface [0.0.0.0 = all, 127.0.0.1 = local only]", "0.0.0.0")
    if args.port:
        port = args.port
    elif args.yes:
        port = 8080
    else:
        while True:
            val = _ask("Port", "8080")
            try:
                port = int(val)
                if 1 <= port <= 65535:
                    break
            except ValueError:
                pass
            print(f"  invalid port {val!r}", file=sys.stderr)
        if _port_in_use(port):
            print(f"  ⚠ port {port} is already in use — the server will fail to bind", file=sys.stderr)

    cmd = [
        sys.executable, "-m", "darlun.server", "--model-dir", str(target),
        "--host", host, "--port", str(port),
    ]
    if gpu_idx is not None:
        cmd += ["--gpu", str(gpu_idx)]
    # VRAM/RAM budgets: explicit --vram-budget-gb/--ram-budget-gb win (a user
    # who "set N GB aside for us" on a shared card); otherwise the fit-based
    # recommendation with the headroom factor.
    if args.vram_budget_gb is not None:
        vram_budget = args.vram_budget_gb
    else:
        vram_budget = max(1.0, gpu_free * HEADROOM)
    if args.ram_budget_gb is not None:
        ram_budget = args.ram_budget_gb
    else:
        ram_budget = max(2.0, ram_free * HEADROOM)
    cmd += ["--vram-budget-gb", f"{vram_budget:.2f}", "--ram-budget-gb", f"{ram_budget:.2f}"]
    # VAE-decode torch.compile is on by default: it is the largest measured win
    # (decode ~8.8s -> ~0.7s, imperceptible 60 dB difference) and the whole
    # point of a fast server; --no-compile opts back out for bit-exact eager.
    if not args.no_compile:
        cmd += ["--compile"]
    # text-encoder page-cache pre-warm is on by default in the server (it reads
    # the encoder into RAM at startup when free RAM clearly covers it + a
    # co-tenant headroom, so the FIRST image encodes in ~3s). --no-prewarm-te
    # opts out; --te-prewarm-headroom-gb widens the safety margin.
    if args.no_prewarm_te:
        cmd += ["--no-prewarm-te"]
    # model-specific inference defaults from the catalog (steps / true-CFG scale
    # / negative prompt) — e.g. the Uncensored Omni build wants 35 steps + CFG
    # 5.0 with a single-space negative prompt to enable true CFG
    defaults = model.get("defaults", {})
    if defaults.get("steps") is not None:
        cmd += ["--steps", str(defaults["steps"])]
    if defaults.get("cfg_scale") is not None:
        cmd += ["--cfg-scale", str(defaults["cfg_scale"])]
    if defaults.get("negative_prompt") is not None:
        cmd += ["--negative-prompt", defaults["negative_prompt"]]
    # persist the launch command so re-launching is just ./run-<model>.sh
    run_script = save_run_script(Path(__file__).resolve().parent, model["id"], model["display"], cmd)
    print(f"  saved launch script: ./{run_script.name}")
    print(f"── Launch ── {' '.join(cmd)}")
    if not args.yes and _ask("Launch now?", "y").lower() not in ("y", "yes", ""):
        print(f"launch manually: {' '.join(cmd)}")
        return 0
    # replace this process with the server so Ctrl-C goes straight to uvicorn
    # (no parent left to print a KeyboardInterrupt traceback)
    try:
        os.execv(cmd[0], cmd)
    except OSError as e:
        print(f"failed to launch server: {e}", file=sys.stderr)
        return 1
    return 0  # unreachable


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="darlun_setup", description="Darlun guided setup")
    p.add_argument("--check", action="store_true", help="hardware + catalog report only")
    p.add_argument("--setup", action="store_true", help="force re-run of the interactive setup")
    p.add_argument("--yes", action="store_true", help="accept recommendations, skip prompts")
    p.add_argument("--model", help="catalog model id (default: recommended)")
    p.add_argument("--quant", help="quantization file (default: recommended)")
    p.add_argument("--gpu", type=int, help="CUDA device index (default: most free)")
    p.add_argument("--host", help="bind interface (default: 0.0.0.0)")
    p.add_argument("--port", type=int, help="server port (default: 8080)")
    p.add_argument("--vram-budget-gb", type=float, help="VRAM to pin for the model (default: fit-based)")
    p.add_argument("--ram-budget-gb", type=float, help="RAM cache budget (default: fit-based)")
    p.add_argument("--no-launch", action="store_true", help="download only, do not launch")
    p.add_argument("--force", action="store_true", help="continue even if hardware is below the model's minimum requirements")
    p.add_argument("--no-compile", action="store_true", help="disable VAE-decode torch.compile in the generated launch (bit-exact eager decode, ~8.8s slower per image)")
    p.add_argument("--no-prewarm-te", action="store_true", help="disable the text-encoder page-cache pre-warm in the generated launch (first image pays a cold ~8.5s encode read)")
    args = p.parse_args(argv)

    catalog = load_catalog()
    if args.check:
        return cmd_check(catalog)

    # no flags and already configured -> point at the saved run script instead
    # of re-running the whole setup (./setup.sh --setup forces a reconfigure)
    explicit = (
        args.yes or args.model or args.quant or args.gpu is not None
        or args.port is not None or args.host or args.vram_budget_gb is not None
        or args.ram_budget_gb is not None or args.no_launch or args.force
        or args.no_compile or args.no_prewarm_te
    )
    if not args.setup and not explicit:
        scripts = sorted(Path(__file__).resolve().parent.glob("run-*.sh"))
        if scripts:
            print("already configured — launch with:")
            for s in scripts:
                print(f"  ./{s.name}")
            print("re-run the guided setup with: ./setup.sh --setup")
            return 0
    return cmd_setup(args, catalog)


if __name__ == "__main__":
    raise SystemExit(main())
