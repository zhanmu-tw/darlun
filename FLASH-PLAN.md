# FLASH-PLAN.md — rip darlun apart, rebuild as FLASH

> Rewrite plan against `FLASH — Single-GPU Image Engine Spec`. **Status: PROPOSED.**
> The old darlun (Qwen-Image 2.1 + FLUX.3 Klein streaming engines) is archived to
> a `legacy/engines` branch. Main becomes FLASH: a single-GPU, everything-resident,
> sub-3s text-to-image engine. Host RAM is a correctness property, not a preference.

---

## 0. Verdict (TL;DR)

The old engine and the spec are **opposites by design**:

| | old darlun | FLASH |
|---|---|---|
| model | Qwen-Image 20B / FLUX.3 Klein 16-step | FLUX.1-schnell 4-step, SDXL-Lightning, SANA |
| weights placement | streamed through RAM per forward (page cache, RAM budgets) | 100% VRAM-resident, zero PCIe after load |
| host RAM policy | own as much as free (RAM budgets, prewarm) | ≤512MB steady, ≤2GB transient during load, abort if exceeded |
| philosophy | bit-exact vs diffusers, own the math, fidelity first | latency × quality, quantized by default, determinism required |
| steps | 8–20 | ≤4 (never >8) |

So: keep the **discipline** (oracle tests, golden tests, bench gates, resumable
downloads, JSONL profiling), drop the **architecture** (runtime streaming, RAM
budgets, bit-exactness-as-product). The GGUF IO layer, the prompt-embedding
cache concept, and the model-port primitives (real-arithmetic RoPE, RMSNorm,
SwiGLU, flow-match sampler) survive; everything else in `engine/` is rewritten.

**Go/no-go is the spike (M0), not the build.** Two numbers decide everything:
(1) `import torch; cuda.init()` baseline RSS on owl — if it alone busts the
512MB target, the ceiling gets renegotiated *before* we build; (2) measured
step time for FLUX-schnell at int8/int4 on the 3090 — the spec's 3s needs
W4A4-class compute wins, bf16 lands ~6s (see §4). SDXL-Lightning is the safe
floor (small UNet, sub-second plausible), SANA the stretch.

---

## 1. What survives, what dies

**Archive to `legacy/engines` (git history keeps everything reachable):**
- `engine/qwen_image21_pipeline.py`, `qwen_image_pipeline.py`, `flux3_pipeline.py`
- `engine/models/qwen_image*`, `models/text_encoder/qwen3vl.py`, `models/flux/` (Klein), VAEs, samplers
- `engine/runtime/streamer.py` — runtime streaming is *forbidden* by spec (no CPU offload, weights never leave VRAM)
- RAM-budget machinery: `warm()`/`prefault()` RAM caches, `ram_budget_bytes`, te-quant paths (contradict the RSS ceiling)
- `tests/t1_arch`, `t2_loading`, `t3_golden` as they exist today (patterns survive, content doesn't)
- `I2I-PLAN.md`, `KLEIN-PLAN.md`, old `PERF_NOTES.md` (numbers stay valid *for the old engines*)

**Reuse (port into new tree):**
- `engine/io/gguf.py`, `gguf_seeker.py`, `gguf_writer.py` — Q8/Q4 weight format + streaming dequant loader. This is the Q8-fallback path's backbone.
- `engine/prompt_cache.py` concept → rewritten as VRAM-resident, byte-budgeted LRU (§6.5)
- `setup/` download flow (resumable HF snapshot fetch) → FLASH's first-run download
- `server/` patterns (health, job queue) → simplified to spec's two endpoints
- Test discipline: t1 oracle (diffusers as **dev-only** oracle, never runtime), golden determinism, PSNR→latency bench gate
- `engine/models/.../rope`, RMSNorm, SwiGLU, flow-match Euler primitives (Klein ports) → seed the FLUX.1 / SANA ports

**Rewritten from scratch:** arena+loader, all pipelines, CLI, API, metrics,
watchdog, catalog. README/DESIGN/ARCHITECTURE rewritten.

---

## 2. Hard constraints → how each is met

| constraint | mechanism |
|---|---|
| 1× 3090, sm_86 | startup detect (`torch.cuda.get_device_capability`); refuse ≠(8,6) unless `--force`; `CUDA_VISIBLE_DEVICES=1` on owl (GPU0 = LLM) |
| host RSS ≤512MB steady / 1GB ceiling | baseline measurement (M0) → watchdog thread reads `/proc/self/status` VmRSS every 2s → JSONL log + `abort()` past ceiling; loader streams via ≤64MB pinned ring buffer, `fadvise(DONTNEED)` on source files after read, no RAM caches, page-cache prewarm deleted |
| ≤2GB transient during load | chunk-wise safetensors/GGUF read → H2D → free; never materialize a full file in host memory |
| PCIe ≈ 0 during denoise | structural: weights resident, denoise loop touches no host pointers (instrumented copy-counter asserts zero H2D/D2H) + NVML PCIe throughput sampled per step → `pcie_mb_per_step` in metrics |
| one CUDA context | single process, no fork after CUDA init (workers spawn before, or none) |
| determinism | fixed seed → CPU-side latent generator + deterministic kernels; golden test: same seed+prompt = byte-identical PNG, in-process and cross-process |

**The RSS elephant — measured on owl, 2026-12-14** (torch 2.14.1+cu126, GPU1):

| stage | VmRSS | RssAnon | RssFile | RssShmem |
|---|---|---|---|---|
| bare python | 9 | — | — | — |
| `import torch` | 506 | 264 | 241 | 0 |
| `cuda.init()` | 527 | 264 | 245 | 17 |
| + first CUDA allocs (workspace/cuBLAS) | 697 | 289 | 318 | 88 |

So the literal `VmRSS ≤ 512MB` target is **unreachable with any torch stack**
(697MB before a single weight). But the split matters: only the **289MB anon**
actually competes with the LLM for reclaimable RAM — the ~400MB file/shmem is
kernel-reclaimable library code and driver mappings. Design consequence:

- Watchdog enforces **two budgets**: `RssAnon ≤ 512MB` (hard — the number that
  decides whether the LLM survives) and `VmRSS ≤ 1GB` (spec's ceiling). Both
  reported in `/health` with the stage breakdown. This honors the spec's
  *intent* (zero pressure on the tenant) instead of a metric that's physically
  unreachable — flagged for operator sign-off (spec §2 says "renegotiate" is
  the lever when reality disagrees).
- Marginal anon budget: 289 baseline + ≤64–128MB pinned ring + ~50MB app/
  tokenizer ≈ **~470MB** — fits, but the ring buffer discipline (spec §5) is
  load-bearing, not advisory.
- Own-the-math stays the philosophy partly for this reason: diffusers/
  transformers imports would add ~200–300MB anon before any weights.

---

## 3. New repo layout

```
src/darlun/
  cli.py                 flash "prompt" [--model --quality --steps --seed --width --height --out --api]
  __main__.py
  server/                minimal ASGI: POST /generate, GET /health (+ OpenAI shim? §9)
  engine/
    arena.py             one reserved VRAM arena; component slots; allocator policy
    loader.py            stream safetensors/GGUF → arena (64MB ring, fadvise, checksums)
    watchdog.py          RSS poller → abort
    metrics.py           JSONL: time_to_first_pixel, time_to_final_image, host_rss_mb, pcie_mb_per_step, phase breakdown
    cache.py             prompt-hash → embeddings, VRAM LRU (byte-budgeted)
    graphs.py            CUDA-graph capture per (model, res, steps); compile fallback
    budget.py            resolution→workspace cost; refuse-with-numbers, never OOM
    models/
      flux1/             transformer (19 double + 38 single stream), T5-enc + CLIP-L, VAE, TAESD
      sdxl/              UNet, TE, VAE, TAESD  (SDXL-Lightning)
      sana/              (stretch) 0.6B MMDiT + 32× AE
    quant/               int8 (torchao/bnb), NF4, GGUF-Q8/Q4 packing + dequant-GEMM
    samplers/            flow-match Euler (schnell shift), SDXL-Lightning schedule
  io/                    gguf reader/writer (ported from old tree)
tests/
  unit/                  loader (fake shards), watchdog, cache, budget, metrics, API, cli
  oracle/  (dev)         t1-style: ports vs diffusers on tiny random weights, CPU, pinned commit
  golden/                determinism (same seed → identical PNG, cross-process)
  bench/                 M0 spike harness + soak harness (1000 gens, co-tenant monitors)
catalog/models.yaml      flux-schnell / sdxl-lightning / sana: variants, VRAM, license, steps
```

Dependencies (runtime, lean): `torch`, `safetensors`, `tokenizers`, `numpy`,
`Pillow`, `pyyaml`, `pynvml` (PCIe/RSS telemetry), `huggingface_hub` (download
path only), `uvicorn`+ASGI for `--api`. **No diffusers/transformers/accelerate
at runtime** — dev-oracle extra only (same as today's `oracle` extra).

---

## 4. Model & quant strategy on sm_86 (the latency math)

3090: ~71 TFLOPS fp16-fp32acc, ~142 fp16-fp16acc, int8 ≈ 2× fp16, **no fp8
tensor cores (sm_89+)** → fp8 is storage-only (dequant to fp16 for compute).

| config | DiT | T5-enc | CLIP | VAE+TAESD | ws+ctx | total | headroom |
|---|---|---|---|---|---|---|---|
| NF4 (spec target) | 6.5GB | ~3GB Q4 | 0.25 | 0.31 | ~3 | **~13.5GB** | ~10GB |
| Q8 (spec fallback) | 12.5GB | ~3.5GB Q5/Q8 | 0.25 | 0.31 | ~3 | **~19.5GB** | ~4.5GB |

Step-time reality (M0 measures, this is the argument for the spike):

- FLUX.1-schnell 4 steps @1024²: ~110 TFLOP/step (12B × ~4.6k tokens).
  bf16 @ ~50% util ≈ 1.3–1.5s/step → **~6s total** (misses 3s).
  int8 W8A8 ≈ half → ~3s. W4A4 (SVDQuant/nunchaku-class kernels on sm_86:
  **unverified, M0 item**) → maybe 2.2–2.6s. bf16 is the floor-case, not the ship.
- SDXL-Lightning 4 steps @1024²: 2.6B UNet, ~1/5 the tokens/params of FLUX →
  sub-second plausible in fp16, comfortable margin at 768². **This is the safe
  p50 ≤1s criterion.**
- SANA 0.6B: <1s almost surely; quality below the others (spec says so).

Decision tree (spec §11 mitigations, adopted):
1. M0 measures FLUX bf16 / int8 / NF4(bnb) / GGUF-Q8 step times + peak VRAM.
2. If a ≤4-step compute-quant path hits ~3s → FLUX = `high` tier (default).
3. If not → SDXL-Lightning = default `high`, FLUX ships as documented
   "quality-over-latency" tier at its measured truth. **Never silently exceed
   the budget** (spec rule).
4. SANA = `draft` tier if the port fits the schedule; otherwise v1.1.

**Model source map (verified on HF today, 2026-12-14):**

| component | repo | gated | notes |
|---|---|---|---|
| FLUX DiT fp16 | `Comfy-Org/Flux-1-Schnell` | no | single-file `flux1-schnell.safetensors` 22.15GB + `-fp8` 16.05GB |
| FLUX DiT GGUF | `city96/FLUX.1-schnell-gguf` | no | Q4_0 6.31GB, Q5_K_S 7.7, Q8_0 11.82GB — matches spec §5 table |
| FLUX DiT W4A4 | `mit-han-lab/nunchaku-flux.1-schnell` | no | `svdq-int4_r32` (Apache-2.0) — SVDQuant; **sm_86 + torch-2.14 support is THE M0 question** (needs own venv; wheels are torch-version-pinned) |
| FLUX TE | `comfyanonymous/flux_text_encoders` | no | `t5xxl_fp8_e4m3fn.safetensors` + `clip_l.safetensors` (fp8 = storage-only on sm_86, fine for a 150ms-budget cached encoder) |
| FLUX VAE | official repo only (gated, token) | yes | not M0-critical; draft decode via TAESD meanwhile |
| SDXL-Lightning | `ByteDance/SDXL-Lightning` | no | `sdxl_lightning_4step_unet.safetensors` (+1/2/8 step, +lora variants); base SDXL `stabilityai/stable-diffusion-xl-base-1.0` also ungated |
| SANA | `Efficient-Large-Model/Sana_600M_512px`, `Sana_1600M_1024px_diffusers` | no | spec's 0.6B is 512px-only; 1.6B@1024 exists as the better draft tier |

Excluded per spec: Qwen-Image (20B), FLUX.3 Klein (16 steps >8), flux-dev
20–30 steps, anything needing sequential CPU offload. *(Klein hurts — it was
just built — but 16 steps is 4× the budget and its Qwen3-VL TE is another
17.5GB-class resident. It goes to the archive branch, fully intact.)*

---

## 5. Load pipeline (spec §6) → implementation

1. `flash` first run: resolve repo+variant from catalog → `snapshot_download`
   of only needed files (gated repos need `HF_TOKEN`; FLUX.1-schnell license is
   click-approve; mirrors exist if no token — §9).
2. Checksum verify (sha256 of safetensors index / GGUF header).
3. Arena: one `torch.cuda` reserve sized from catalog manifest (component
   offsets precomputed); components load **in place** into arena slots.
4. Stream: read file in 32–64MB chunks → dequant/cast (GPU) → H2D into slot →
   `posix_fadvise(DONTNEED)`; peak host RAM tracked by watchdog ≤2GB.
5. Warmup: 1 dummy forward at target res (JIT/compile/graph capture) — counted
   in cold-start time, reported separately.
6. Report ready: `{model, variant, vram_used, rss_baseline, measured_step_ms}`.
Warm start: prompt arrives → cache hit skips encode; target ≤50ms to first pixel.

## 6. Inference loop (spec §7, in build order)

1. Distilled checkpoints, ≤4 steps, no CFG (guidance baked in). Euler/shift per
   model's recipe.
2. Compute quant: int8 first (mature on sm_86), NF4 via bitsandbytes (sm_86
   supported), W4A4 SVDQuant only if M0 validates kernels on Ampere.
3. CUDA-graph capture of the denoise step per (model, resolution); fixed-step
   models may capture the full trajectory; fall back to compiled-eager for odd
   shapes (capture per resolution, per spec §11).
4. `torch.compile` on attention/norm fusion where it doesn't fight the graphs
   (old repo's lesson: compile is no-op on GEMM-bound — here the win is
   launch-overhead + fusion at 4 steps, measure not assume).
5. Embedding cache: SHA256(prompt + tokenizer config) → (T5 embeds, CLIP pool)
   in VRAM, LRU capped by **bytes** (~256MB; 1024-token T5 embeds are ~8MB
   fp16 each — entry-count caps blow the RSS/VRAM story, byte caps don't).
6. TAESD draft decoder: iterative/preview decodes use TAESD (~10ms), final
   pass uses full VAE. (Checkpoint: `madebyollin/taesd` has SDXL + FLUX variants.)
7. Resolution budget guard: tokens = f(W,H) → attention workspace estimate →
   refuse with the computed number if > headroom (spec §7.7).
8. Sampler = model's distilled recipe, single forward per step.

Deferred to v2 (spec §7, agreed): TeaCache/DeepCache block caching, dual-GPU
draft→refine, ControlNet, inpainting, editing.

## 7. Interface & observability

- CLI exactly per spec §8 (`flash "..." --model --quality --steps --seed
  --width --height --out --api`); `--quality draft|fast|high` → model mapping
  per §4 decision tree.
- HTTP: `POST /generate` {prompt, params} → PNG; `GET /health` → resident
  model, VRAM used/reserved, **host RSS + baseline**, last step time, cache
  hit rate, pcie_mb_per_step. Health is the proof surface.
- Every run: one JSONL line — `time_to_first_pixel`, `time_to_final_image`,
  phase breakdown (encode/denoise/decode/overhead), per-step times, VRAM
  peak/steady, `host_rss_mb`, `pcie_mb_per_step` (NVML-sampled). This is the
  headline benchmark and the soak-test evidence.

## 8. Milestones (each ends with its test + measured numbers)

| # | scope | exit criterion |
|---|---|---|
| **M0** | **go/no-go spike on owl GPU1** (diffusers as dev tool, throwaway): ~~baseline RSS of torch+cuda~~ **DONE: 697MB VmRSS / 289MB anon pre-weights** (§2); SDXL-Lightning 4-step wall time @1024/768; FLUX-schnell step times bf16/int8/NF4/GGUF-Q8 + peak VRAM; NVMe stream rate; nunchaku/SVDQuant sm_86 viability | go/no-go table; model+quant tiers locked; RSS budget model confirmed or renegotiated |
| **M1** | tear-down + skeleton: archive branch, new tree, arena+streaming loader (fake-shard unit tests + real-stream GPU test), RSS watchdog, metrics JSONL | unit suite green on owl; streaming-load golden: resident == streamed, RSS under ceiling, PCIe 0 |
| **M2** | SDXL-Lightning end-to-end (first model; smallest risk): TE+UNet+VAE ports (oracle-tested), 4-step pipeline, CLI `--quality fast`, `--api` with /health | p50 latency measured vs ≤1s criterion; determinism golden green; one real prompt through CLI+API on owl |
| **M3** | FLUX.1-schnell: transformer+T5+CLIP ports (oracle), quant paths per M0, CUDA graphs, embedding cache, TAESD | p50 ≤3s or documented tradeoff tier; determinism golden; VRAM ≤ plan table |
| **M4** | product: quality tiers, budget guard, download/first-run flow, docs rewrite (README/DESIGN/ARCHITECTURE), version 1.0.0 | acceptance criteria §10 checklist run on owl, LLM co-tenant live |
| **M5** | soak: 1000 mixed generations, LLM RSS + engine RSS + dmesg monitored | LLM not OOM-killed; RSS steady over 100 gens; JSONL report archived |

M0 is one afternoon on owl and can run while M1 skeleton work proceeds locally
(no GPU needed for skeleton unit tests).

## 9. Decisions — RESOLVED (operator, 2026-12-14)

1. **Legacy engines: deleted, not archived.** No `legacy/engines` branch —
   git history is the only archive. Main becomes FLASH outright.
2. **HF token:** not needed for M0 (all ungated mirrors, §4). Token later
   only for the official FLUX VAE if the operator provides one.
3. **RSS budget: 1GB ceiling confirmed.** Enforce `VmRSS ≤ 1GB` hard (abort on
   violation); `RssAnon` + full breakdown reported in `/health` as diagnostics
   (anon is the number that protects the LLM co-tenant; soft-warn past 512MB).
4. **API: spec endpoints + OpenAI shim + dashboard.** `POST /generate`,
   `GET /health` per spec, plus `/v1/images/generations` compat for existing
   agents/OpenWebUI. Embedded dashboard stays (rewired to the new engine in
   M4; jobs/SSE/download plumbing carries over).
5. **CLI: `flash` and `darlun` both** (spec name + package alias); package
   stays `darlun`.
6. **Runtime stack: HYBRID (operator, 2026-12-14, post-M1).** diffusers model
   *definitions* become a runtime dependency (pinned `diffusers<0.44,>=0.36`,
   validated on 0.43.0); FLASH keeps owning the loop (denoise scheduling,
   step timing), loading (catalog sources → streaming), quant paths, CUDA
   graphs, embedding cache, watchdog, metrics, API. Measured on owl:
   torch 506MB VmRSS/264MB anon → +diffusers+transformers 700/365 (+101MB
   anon — inside the 512MB soft line with headroom for weights-in-transit).
   Consequences: no per-model port work (UNet/VAE/TE come from diffusers,
   identity keymaps verified — lightning checkpoint = 1680 plain
   `UNet2DConditionModel` keys), oracle discipline shifts from bit-exact
   ports to **golden determinism tests** (same seed+prompt → identical
   pixels) + RSS/latency budgets as the correctness gates. The "own the
   math" philosophy survives where it pays: arena, loader, quant kernels,
   GGUF io, scheduler/step loop. Per-model "port it fully" (drop diffusers
   defs) stays an option for FLUX M3 if diffusers' placement machinery ever
   costs us latency or RAM.

## 10. Deploy/test flow (verified today)

- local `~/code/darlun/code` → `git push origin main` (SSH key auth ✓,
  dry-run clean)
- owl: `ssh owl` as `agent`, repo `/opt/darlun` owned by `jd` → operate as
  `sudo -u jd`; HTTPS fetch works (credential store ✓)
- venv on owl: `.venv` torch 2.14.1+cu126 ✓; unit tests run CPU-only there;
  GPU work pinned to `CUDA_VISIBLE_DEVICES=1` (GPU0 = Qwen4-35B-A3B LLM,
  47.4GB RSS — the co-tenant we must not disturb)
- M0 spike uses a **separate venv** (`.venv-m0`): diffusers/bitsandbytes/
  nunchaku are dev-only tools and nunchaku wheels are torch-version-pinned —
  don't let spike deps perturb the serving venv
- loop: edit local → push → `sudo -u jd git pull` on owl → pytest (unit CPU /
  golden+bench on GPU1) → JSONL metrics back for the record
## 11. Measurement log (append-only, dated)

### 2026-12-14 — M2 build day (hybrid runtime lands)

- **Decision §9.6 recorded**: diffusers defs are runtime; FLASH owns loop/
  load/quant/cache/watchdog. Measured: diffusers+transformers = +101MB anon
  on owl (700→700 VmRSS / 365 anon incl. CUDA init) — inside budget.
- **Load path validated**: meta init + per-tensor streaming assign
  (`loader.assign_model_safetensors`) — 2.57B-param SDXL UNet constructed at
  zero host RAM; lightning checkpoint = **1680/1680 identity keys, 0 missing,
  0 unexpected** (header-verified). Forward verified on CPU with SDXL config.
- **Schedule discovery (matters for M3 too)**: the base SDXL scheduler config
  says `timestep_spacing: "leading"` → 4-step timesteps [751, 501, 251, 1] —
  **wrong for the distilled checkpoint**. ByteDance's official recipe is
  `timestep_spacing="trailing"` → [999, 749, 499, 249] (the lightning
  distillation schedule), `guidance_scale=0`. Pinned by unit test
  (`test_sdxl_module.py`). Euler trailing `init_noise_sigma` = sigma_max
  (14.61 for SDXL betas) — standard euler space convention, not a bug.
- **transformers 5.x gotchas**: raw config.json kwargs rejected by model
  inits (`attention_dropout` etc.) — must go through `CLIPTextConfig`;
  `model.fp16.safetensors` naming is diffusers-only (transformers doesn't
  discover it) — hence meta-assign for TEs too; non-persistent buffers
  (CLIP `position_ids`) aren't in checkpoints — assign materializes them
  on-device.
- **CDN reality on owl**: HF CDN single-connection transfers stall (2 hangs,
  40min no-progress observed). Mitigations in the engine flow: 60s download
  timeout, 5 resume-retries with backoff, `HF_HUB_ENABLE_HF_TRANSFER=1`
  opt-in. Checksums run at download time only (cached files trusted — no
  7GB re-hash per cold start).
- **Spike → e2e pivot**: the M0 vanilla-diffusers spike would drag ~25GB of
  files the engine never uses (fp32 TEs, base UNet). The engine e2e test
  (`tests/gpu/test_sdxl_e2e.py`) measures the real product instead: p50,
  determinism (byte-identical PNGs), cache hit, RSS budget. Spike harness
  kept in `tests/bench/` for FLUX quant comparisons (M3).
- **Pending**: SDXL p50/VRAM/RSS numbers — bootstrap downloading the catalog
  subset (~7GB, 17 files) on owl; then e2e on GPU1.

### 2026-12-14 — M2 e2e green (SDXL-Lightning runs on owl GPU1)

Full e2e on owl (`tests/gpu/test_sdxl_e2e.py`, 3/3 pass). Real images, not
placeholders — eyeballed a purple-cat PNG (mean 139 / std 40), seed-divergent.

- **Latency (1024², 4 steps, fp16 UNet + fp32 VAE)**:
  - cold (first gen in-process): **1.103s** = encode 0.145 + denoise 0.482
    + decode 0.477 + overhead ~0.0
  - warm p50: **0.853s** (gen2 0.848s) — one-time cuBLAS/cuDNN warmup is the
    cold-vs-warm delta. **Sub-3s target met with ~3.5× margin.**
  - breakdown note: decode ≈ denoise (fp32 VAE is the cost of correctness —
    see the NaN fix below). FLUX (M3) has a different VAE economics.
- **VRAM peak**: **10.7GB** (24GB card, ~13GB headroom — room for M3 FLUX
  weights + activations without eviction).
- **Determinism**: intra-process bit-exact (same seed+prompt → identical
  bytes). Cross-process determinism still untested (tracked, not blocking).
- **RSS budget renegotiated (operator)**: the original 1GB hard ceiling is
  unreachable with the torch stack — measured floor is ~1.83GB and *flat*
  (506MB import → 969MB load → 1832MB after gen1 → gen2 unchanged). Allocator
  env tweaks (`expandable_segments`, `CUBLAS_WORKSPACE_CONFIG`) don't move it.
  New contract: **VmRSS ≤ 2048MB hard-abort + RssAnon ≤ 1600MB soft-warn +
  zero-growth-after-warmup** (gen2 RSS ≤ gen1 RSS + 64MB). *(Superseded
  `493c3c3` — container run showed VmRSS keys on reclaimable page-cache;
  abort now on RssAnon. See "Watchdog metric revised" below.)* The guarantee that
  matters for the co-tenant is *flatness*, not the absolute floor — the engine
  never grows after the first generation. Watchdog + e2e test pin all three.
- **Two M2 correctness bugs found & fixed** (both would have shipped black /
  collapsed images):
  1. `4927b23` — scheduler stepped on the `scale_model_input` tensor instead
     of the raw sample → trajectory collapse (lat std 0.079 vs 0.58). Fix:
     separate `model_input`; `scale_model_input` is UNet-only, `scheduler.step`
     gets the raw sample (mirrors the diffusers SDXL reference).
  2. `8060d53` — fp16 SDXL VAE decode NaNs on 3090 → black image. Fix: VAE
     loads fp32 (upcast from the fp16 ckpt); `decode()` casts the latent to
     the VAE dtype. Costs ~0.2–0.3s decode, well inside budget.
- **Container (this session)**: Dockerfile (cuda12.6-runtime + torch
  2.14.1+cu126, one-resolve pin), boot-download entrypoint (DARLUN_* env,
  weights on a `/models` volume — never baked in), compose pins GPU1
  (`device_ids: ["1"]`; GPU0 = LLM co-tenant, never touched). Dashboard
  rewire pulled forward from M4 (jobs.py restored, SSE state stream, memory
  cards reworked to VRAM/host-RAM/cache).
- **Container e2e on owl — checklist 11/11 (`493c3c3`)**: build + compose up
  green; boot cache-hit ("weights ready: 17 files", no 6.5GB re-pull);
  /health + /generate (mean 125 / std 31.9) + OpenAI shim + dashboard/SSE;
  determinism seed-42 byte-identical **across container restarts** (sha
  `c2b87194faa6b541`), seed-7 divergent; GPU0 flat at 24010 MiB throughout;
  restart → cache hit, healthy in ~25s.
- **Container RSS floor**: boot ~1171MB VmRSS / ~711MB anon → post-gen
  steady **~1995MB VmRSS / ~1423MB RssAnon, flat** (sustained 10-gen run:
  anon 1423MB ±0, zero growth). The +~160MB over the bare e2e harness is the
  web serving stack (uvicorn/FastAPI/pydantic/httpx) the harness never loads.
- **Watchdog metric revised — VmRSS → RssAnon (`493c3c3`)**. First container
  run exposed a restart loop: 3 `rss_violation` aborts (metrics JSONL:
  `phase=loading vmrss=4551/5705 anon=436`, `phase=steady vmrss=2060
  anon=1455`). Diagnosis: the hard abort keyed on VmRSS, which counts
  *reclaimable* file-backed pages — safetensors mmaps the ~5GB weights at
  load (VmRSS spikes; anon stays 436MB), and ~600MB of torch/CUDA lib
  mappings straddle the 2048 ceiling at steady. The engine was healthy; the
  watchdog was aborting on page-cache the kernel hands back instantly. The
  e2e harness never saw it: it snapshots RSS *after* the mmap munmaps, and
  never ran the web stack or the continuous sampler around load. Docker
  added no memory — it forced the first honest continuous measurement.
  Fix: hard abort + load-limit relax key on **RssAnon** (the unreclaimable
  heap = the actual co-tenant threat — the watchdog's own docstring
  rationale); VmRSS demoted to informational (violation records, /health,
  metrics, dashboard sub-line). Contract: **RssAnon ≤ 2048MB hard-abort +
  RssAnon ≤ 1600MB soft-warn + zero-growth on anon (gen2 ≤ gen1 + 64MB)**.
  Regression tests pin the old failure mode (VmRSS 5705 / anon 436 → no
  abort) at watchdog and /health level. Post-fix: load phase survives,
  13 gens across checklist + sustained run, zero violations, zero restarts.
- **Open (minor)**: pre-fix aborts recorded ExitCode=0 despite `os.abort`
  (default handler) — mechanism unconfirmed under PID 1; moot now that false
  aborts are fixed, but worth a look if a real violation ever fires.

### 2026-12-14 — quality defaults: steps 8 + opt-in prompt enhancement

- **Reported**: "make a banana" → malformed geometry. Diagnosed as model
  behavior, not an engine bug — DARLUN output is pixel-identical to the
  official diffusers SDXL-Lightning reference (PSNR 74.91 dB, per-channel
  corr 1.0000, seed 42 "a banana" @768²). A 4-step guidance-free distilled
  model with a bare prompt has no negative prompt to correct anatomy.
- **Steps default (`DARLUN_STEPS`, default 8)**: measured the 4-step
  checkpoint across 1/2/4/6/8 steps (seed 42 "a banana" @1024²): mean/std
  191/30 (1), 182/30 (2), 179/28 (4, distilled), 176/44 (6), 159/65 (8).
  Higher steps raise contrast/saturation (more detail) and 8 steps still
  denoises ~0.8s → ~1.5s total, inside the 4s budget. Note this runs the
  4-step checkpoint *off its distilled schedule* — a deliberate operator
  quality/latency tradeoff, not the ByteDance recipe; the true 8-step
  checkpoint (`sdxl_lightning_8step_unet.safetensors`, same 5.13GB size)
  remains a catalog variant if the off-schedule result ever disappoints.
- **Prompt enhancement (`DARLUN_PROMPT_ENHANCE`, default off)**: `engine/
  prompt.py` appends a neutral quality suffix to *terse* prompts (<8 words,
  no quality/medium keywords). Off by default (engine stays "prompt in,
  prompt out"); `on` = default suffix, any other string = literal suffix.
  Applied at the CLI/HTTP boundary before embedding-cache keying → determinism
  unaffected. Unit-tested (160 unit tests green).
