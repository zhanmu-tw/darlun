#!/usr/bin/env python
"""M0 go/no-go spike — FLASH spec validation on the 3090 (owl, GPU1).

DEV-ONLY harness: uses diffusers/bitsandbytes/nunchaku as throwaway oracles.
None of these are runtime dependencies of FLASH (FLASH-PLAN.md §3).

Subcommands:
  rss              host-RAM stage table (import torch -> cuda.init -> allocs)
  sdxl             SDXL-Lightning 4-step latency @ 1024/768, RSS, peak VRAM
  flux-nunchaku    SVDQuant W4A4 (svdq-int4_r32) viability + step times
  flux-bnb         bitsandbytes NF4 path (needs HF_TOKEN: gated official repo)
  all              rss + sdxl + (nunchaku/bnb if available)

Env:
  CUDA_VISIBLE_DEVICES=1   required (GPU0 is the LLM co-tenant)
  HF_HOME                  model cache (default /opt/darlun/models/hf)

Every measurement prints one JSON line: {"probe":..., "metric":..., ...}
"""
import argparse
import json
import os
import time

os.environ.setdefault("HF_HOME", "/opt/darlun/models/hf")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def emit(**kw):
    kw.setdefault("probe", "m0")
    print("JSONL " + json.dumps(kw, default=str), flush=True)


def rss_split():
    """VmRSS/RssAnon/RssFile/RssShmem in MB. Anon is the number that competes
    with the LLM co-tenant for reclaimable RAM (FLASH-PLAN.md §2)."""
    d = {}
    with open("/proc/self/status") as f:
        for line in f:
            for k in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
                if line.startswith(k):
                    d[k.lower()] = int(line.split()[1]) // 1024
    return d


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA — run on owl with CUDA_VISIBLE_DEVICES=1")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 6):
        emit(warn=f"device {name} cap {cap} != sm_86 — spec targets 3090")
    emit(device=name, capability=cap, free_vram_mb=torch.cuda.mem_get_info()[0] // 2**20)
    return torch


# ---------------------------------------------------------------- rss probe

def probe_rss():
    emit(stage="bare", **rss_split())
    import torch  # noqa: F401
    emit(stage="import_torch", secs=round(time.time() - _T0, 1), **rss_split())
    torch.cuda.init()
    emit(stage="cuda_init", secs=round(time.time() - _T0, 1), **rss_split())
    x = torch.zeros(256, 1024, 1024, device="cuda", dtype=torch.float16)  # 512MB device
    torch.cuda.synchronize()
    emit(stage="first_allocs", secs=round(time.time() - _T0, 1), **rss_split())
    del x
    emit(stage="after_free", note="RSS does not shrink (allocator/driver hold)", **rss_split())


_T0 = time.time()


# --------------------------------------------------------------- sdxl probe

def probe_sdxl(resolutions=((1024, 1024), (768, 768)), steps=4, runs=3):
    torch = require_gpu()
    from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
    from huggingface_hub import hf_hub_download

    emit(model="sdxl-lightning-4step", steps=steps, dtype="fp16", cfg=0.0)

    unet_path = hf_hub_download("ByteDance/SDXL-Lightning",
                                "sdxl_lightning_4step_unet.safetensors")
    emit(model_file=unet_path, size_gb=round(os.path.getsize(unet_path) / 2**30, 2))

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16)
    emit(stage="base_pipe_loaded", **rss_split())

    # swap in the lightning UNet (full-weight replacement, not lora)
    from safetensors import safe_open
    import safetensors.torch as st
    with safe_open(unet_path, framework="pt") as f:
        keys = list(f.keys())
    emit(unet_keys=len(keys), sample_keys=keys[:3])
    state = st.load_file(unet_path)
    unet = UNet2DConditionModel.from_config(pipe.unet.config)
    missing, unexpected = unet.load_state_dict(state, strict=False)
    emit(unet_swap=True, missing=len(missing), unexpected=len(unexpected),
         missing_sample=missing[:3], unexpected_sample=unexpected[:3])
    pipe.unet = unet.to(dtype=torch.float16, device="cuda")
    pipe.vae.to(dtype=torch.float16, device="cuda")
    pipe.text_encoder.to(dtype=torch.float16, device="cuda")
    pipe.text_encoder_2.to(dtype=torch.float16, device="cuda")
    torch.cuda.empty_cache()
    emit(stage="resident", vram_alloc_mb=torch.cuda.memory_allocated() // 2**20,
         vram_reserved_mb=torch.cuda.memory_reserved() // 2**20, **rss_split())

    prompt = "a purple cat wearing a tiny top hat, studio photo"
    for (w, h) in resolutions:
        marks = []

        def cb(pipe_, step, timestep, kwargs):
            marks.append(time.time())

        def run_once():
            marks.clear()
            t0 = time.time()
            pipe(prompt, width=w, height=h, num_inference_steps=steps,
                 guidance_scale=0.0,
                 generator=torch.Generator("cpu").manual_seed(42),
                 callback_on_step_end=cb,
                 callback_on_step_end_tensor_inputs=["latents"])
            torch.cuda.synchronize()
            marks.append(time.time())
            total = time.time() - t0
            per_step = [round(b - a, 3) for a, b in zip(marks, marks[1:])]
            return total, per_step

        warm, _ = run_once()
        timings, per_step = [], []
        for _ in range(runs):
            t, ps = run_once()
            timings.append(t)
            per_step = ps
        p50 = sorted(timings)[len(timings) // 2]
        emit(size=f"{w}x{h}", warm_s=round(warm, 2),
             total_s=[round(t, 2) for t in timings], p50_s=round(p50, 2),
             per_step_s=per_step,
             vram_peak_mb=torch.cuda.max_memory_allocated() // 2**20,
             vram_reserved_mb=torch.cuda.memory_reserved() // 2**20,
             **rss_split())
    emit(verdict="see p50_s vs spec: sdxl-lightning p50 <= 1s (FLASH spec §10.2)")


# -------------------------------------------------------- nunchaku (W4A4)

def probe_flux_nunchaku():
    torch = require_gpu()
    try:
        import nunchaku
    except ImportError:
        emit(skip="nunchaku not installed (pip install nunchaku; wheel must match torch)")
        return
    emit(nunchaku_version=getattr(nunchaku, "__version__", "?"))
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("mit-han-lab/nunchaku-flux.1-schnell",
                           "svdq-int4_r32-flux.1-schnell.safetensors")
    emit(model_file=path, size_gb=round(os.path.getsize(path) / 2**30, 2))
    # API is version-dependent; adapt on first real run.
    try:
        from nunchaku import NunchakuFluxTransformer2DModel
        from nunchaku.pipelines import SVDQuantFluxPipeline
        transformer = NunchakuFluxTransformer2DModel.from_pretrained(
            "mit-han-lab/nunchaku-flux.1-schnell",
            transformer_weights=path, device="cuda", dtype=torch.float16,
            attention="flash")
        emit(stage="transformer_loaded",
             vram_alloc_mb=torch.cuda.memory_allocated() // 2**20, **rss_split())
    except Exception as e:  # noqa: BLE001 — spike: report, don't fix
        emit(error=f"nunchaku API mismatch: {type(e).__name__}: {e}")
        return


def probe_flux_bnb():
    if not os.environ.get("HF_TOKEN"):
        emit(skip="flux-bnb needs HF_TOKEN (gated black-forest-labs/FLUX.1-schnell)")
        return
    emit(todo="assemble FluxPipeline + BitsAndBytesConfig 4-bit; measure step times "
             "vs nunchaku; needs transformer config — blocked on official-repo access")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", nargs="?", default="all",
                    choices=["rss", "sdxl", "flux-nunchaku", "flux-bnb", "all"])
    args = ap.parse_args()
    probes = {"rss": probe_rss, "sdxl": probe_sdxl,
              "flux-nunchaku": probe_flux_nunchaku, "flux-bnb": probe_flux_bnb}
    todo = list(probes.values()) if args.probe == "all" else [probes[args.probe]]
    for p in todo:
        try:
            p()
        except Exception as e:  # noqa: BLE001 — spike harness keeps going
            emit(error=f"{p.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()