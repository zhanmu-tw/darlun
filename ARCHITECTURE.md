# Darlun — Architecture & Design Review Brief

> Audience: senior engineer reviewing for correctness, performance, and
> robustness improvements. Every claim below is grounded in the source under
> `src/darlun/` and measured numbers in `PERF_NOTES.md`. Section 9 is the part
> to read hardest — it lists the places we most expect there to be a better way.

## 1. What it is

Self-hosted **Qwen-Image 2.1** inference server for small/contended GPUs. It
re-implements the model math (transformer, text encoder, VAE, sampler) from
scratch, **bit-exact against HuggingFace `diffusers`/`transformers`** for the
default path, and adds a **layer-streaming engine** so a >24 GB model can run on
small VRAM, plus an OpenAI-compatible HTTP API.

Core design bets (each is reviewable):
- **Own the model math.** No `diffusers` at runtime — only the tokenizer and the
  `AutoProcessor` (chat template + image-patch handling) come from
  `transformers`. Rationale: total control over placement/streaming/precision.
  Cost: we own fidelity to the reference (see §5 oracle).
- **Streaming over fitting.** Construct the model on the **meta device**
  (no allocation), then materialise transformer blocks on demand from a
  **seeker** (mmap'd weights) through forward hooks. Big model on small VRAM by
  streaming, with a pinned hot set.
- **Bit-exact by default, opt-in fast.** The default generation path must match
  the reference exactly; anything ULP-lossy (`torch.compile`, quantization) is
  behind a flag and tested in isolation.

## 2. Entry points & process model

- `darlun_setup.py` — guided setup CLI (hardware scan → requirements gate →
  model/quant selection → download → write `run-<model>.sh` → launch). Pure
  logic in `src/darlun/setup/__init__.py`.
- `python -m darlun.server` — the server (`src/darlun/server/__main__.py`).
  Loads one pipeline into one process, one GPU, then runs an ASGI app.
- `python -m darlun.tools.quantize_te` / `.bench_ab` — offline tools (§8, §6).

**Process model:** a **single** process holds a **single** CUDA context and a
**single** pipeline instance. Async jobs run on a **one-worker daemon thread**
(`server/jobs.py: JobManager`). The GPU is treated as one serial resource — there
is no multi-process, no MPS, no multi-stream. (Review target: §9.1.)

## 3. Request lifecycle (text-to-image)

`POST /v1/images/generations` (sync) or `/v1/images/jobs` (async) →
`server/app.py::_generate` → `DarlunQwenImage21Pipeline.generate()`
(`engine/qwen_image21_pipeline.py:407`, `@torch.inference_mode`):

1. **Encode** — `_encode_prompt` runs the chat template via `AutoProcessor`,
   runs the **text encoder** to *pre-final-norm* hidden states, strips the
   system-role prefix (`_drop_idx`), gathers valid tokens, tracks
   `<|image_pad|>` positions → `(prompt_embeds [B,L,4096], mask, image_pad_mask)`.
   If the mask carries no information it is dropped to `None` (attention backends
   reject a trivial mask). A no-information batch-1 T2I mask is therefore `None`
   (this is why the denoise path hits the FLASH attention backend — see §4.2).
2. **Offload TE** — free the TE's ~1.2 GB embed table between generations.
3. **Latents** — packed noise from a **CPU generator** (reproducibility), moved
   to device, `_pack_latents`.
4. **Joint sequence layout** — text tokens + target image slots share one
   sequence; each CFG branch carries its own `img_mask`.
5. **Schedule** — Turbo uses an explicit `sample_sigmas` grid; otherwise a
   dynamic-σ Euler grid (`models/sampler/flow_match_euler.py`).
6. **Denoise loop** — `for i in steps: transformer(latents, embeds, t, …)`;
   optional true-CFG (two forward passes, `neg + s*(pos-neg)`, no per-token norm
   rescale). Only the trailing image-token slice is kept (`[:, -latents.shape[1]:]`).
7. **Decode** — `_unpack_latents` → denorm (`z*std+mean`, note *multiplication*,
   differs from 1.0) → VAE. Full-res decode when it fits (seamless,
   `torch.compile`-able); tiled otherwise. If VRAM is tight the transformer
   pin-set is offloaded just for decode and re-pinned after.

`progress_cb(phase, step, total)` drives SSE progress (`/events`).

## 4. Engine subsystems

### 4.1 Transformer — `engine/models/qwen_image21/transformer.py`
Single-stream MMDiT ported from `diffusers` and **bit-exact-verified on tiny
random weights** (`tests/t1_arch/test_qwen_image21_transformer.py`). Points to
review:
- **Block-causal attention** via a **multi-pass SDPA** path (causal over the
  joint sequence, bidirectional within each image block). Implemented as a
  segment loop (`for start,end,is_text in segments`) → `_sdpa_model_layout`.
  No `flex_attention`. With a `None` mask on B=1 T2I this dispatches to the
  **flash** backend; any real bool mask falls back to **EFFICIENT** on the 3090.
- **RoPE**: complex-number reference path, plus a real-arithmetic path
  (`rope_real`, tuple `(cos,sin)`) added so `torch.compile` of the transformer
  has no graph breaks. Equivalence is tested (`tests/unit/test_rope.py`).
- **QK-norm**, **ZeroCenterRMSNorm** (scale-1 stored), **SwiGLU FFN**, shared
  modulation projection. Parameter names match `diffusers` (identity keymap).
- `_run_blocks`/`_blocks` split so `--compile-transformer` can compile just the
  block body; **measured no gain** on the 3090 (roofline — see §7).

### 4.2 Text encoder — `engine/models/text_encoder/qwen3vl.py`
Qwen3-VL **8B text tower** (hidden 4096, 36 layers, interleaved **mrope**, 151k
vocab). Output convention (pre-final-norm, masked-gather, system-prefix strip)
is load-bearing — the MMDiT is trained against *this exact* space. This is why
the TE cannot be swapped for another LLM or a generic embedding endpoint. The
vision tower and `lm_head` are **never loaded** (skipped by the keymap).

### 4.3 VAE — `engine/models/vae/qwen_image21_vae.py`
Wan-family RGBA VAE, ~0.64 GB. Supports **tiling** for low-VRAM decode. The
`--compile` win (8.8 s → ~0.7 s) is `torch.compile` on `_full_res_decode`
(gated on `_full_res_decode_fits`). Validated imperceptible: **60.4 dB PSNR** vs
eager (seed 1234).

### 4.4 Sampler — `engine/models/sampler/flow_match_euler.py`
Flow-matching Euler. Turbo's explicit σ grid wins over the dynamic grid when
present.

### 4.5 Streaming runtime — `engine/runtime/streamer.py`
`NaiveBlockStreamer`: meta model + per-block **materialize → run → free** via
forward hooks. Two tiers: a **pin set** (first `pin_blocks`, sized from
`vram_budget_bytes` minus `_PIN_HEADROOM_BYTES = 3.5 GB`) stays resident; the
rest stream per forward. **Bit-identical regardless of tiering** (same ops, same
weights; only placement changes). Streaming is **synchronous** — no prefetch
(Review target: §9.2).

### 4.6 Seekers — `engine/io/seekers.py`, `io/gguf_seeker.py`
Per-tensor lazy reads from safetensors (mmap) or GGUF (dequant on the target
device). Optional LRU **RAM cache** bounded by `ram_budget_bytes`. Two distinct
pre-warm mechanisms (this distinction is subtle and worth a review pass):
- **`warm()`** — clones weights into **owned anonymous** RAM (immune to
  eviction) but the kernel can only reclaim it via **swap**; the code refuses to
  own more than `MemAvailable − 6 GiB`, so it is off on co-tenant boxes.
- **`prefault()`** (new) — reads the file into the **OS page cache** (reclaimable,
  can't force swap) when free RAM ≥ size + headroom. Default TE pre-warm. Moves
  the one-time NVMe read from the first image to startup.
`RemappedSeeker` translates our names → checkpoint keys and limits warm/prefault
to the keys actually used (skips vision/lm_head).

### 4.7 Quantization — `io/gguf_seeker.py`, `io/gguf_writer.py`, `tools/quantize_te.py`
Reads unsloth-style GGUF quants for the **transformer** (product path). A
streaming **Q8_0** TE converter + loader exist (`--te-quant q8`) but are
**measured slower on the reference box** and are opt-in/non-default (§7, §9.3).

## 5. Correctness model

- **Oracle tests** (`tests/t1_arch/`) compare each module against `diffusers`/
  `transformers` on tiny random weights, bit-for-bit.
- **Streaming golden** (`tests/t3_golden/`) asserts streaming == resident.
- **A/B gate** (`tools/bench_ab.py`) — `gen`/`cmp` with a **PSNR quality gate**,
  used to validate `--compile`.
- The rule: *default path stays bit-exact; ULP-lossy only behind a flag, tested
  separately.* This constraint is deliberate and shapes many perf decisions — a
  reviewer should challenge whether it is still the right product trade-off.

## 6. Product layer

- **Catalog** — `catalog/models.yaml` (models + quant ladders + `fit` floors +
  `fixed_sizes`) and `catalog/tiers.yaml`. Setup recommendations derive from it.
- **Setup** — `setup/__init__.py`: `detect_hardware` (VRAM/RAM/disk, co-tenant
  aware), `assess_requirements` (hard floors **block**, fast-path shortfalls
  **warn**, `--force` escape), `download_model` (resumable),
  `save_run_script`. The generated `run-*.sh` emits `--compile` by default.
- **Server API** — `server/app.py`:
  `GET /health`, `/v1/models`, `/v1/system`, `/v1/engine`;
  `POST /v1/images/generations` (OpenAI-compatible, b64);
  `POST /v1/images/jobs` + `GET …/jobs/{id}` + `/download` + `/events` (SSE);
  an embedded `/dashboard`.
- **Jobs** — `server/jobs.py`: in-memory dict + a `queue.Queue` drained by one
  worker thread; results held as **PNG base64 in RAM**. (Review targets: §9.1,
  §9.5, §9.6.)

## 7. Measured performance (reference box: 2× RTX 3090, GPU1 on **x4**, strata co-tenant)

Turbo, 1024 px, 8 steps, cfg 1.0 (`PERF_NOTES.md`):

| config | encode | denoise | decode | total |
|---|---|---|---|---|
| eager, RAM warm | 3.1 | 6.3 | 8.8 | 18.2 |
| + VAE compile | 3.1 | 6.3 | **0.8** | ~10.6 |
| co-tenant (streamed TE) | 8.5–10.6 | 6.3 | 0.7 | ~15.6 |

Roofline analysis (see `PERF_NOTES.md`):
- **Denoise ≈ hardware floor** (~6.3 s). 1024/8-step ≈ 530 TFLOP on a 3090 →
  GEMM-bound; `torch.compile` gives nothing; block-level compile confirmed no
  gain. Lower only via fewer steps / lower res / faster GPU / sub-8-bit GEMM.
- **Decode solved** by `--compile`.
- **Encode is I/O-bound**: bytes off NVMe every prompt unless the TE stays
  resident, which needs ~24 GB free RAM. **Q8_0 TE measured *slower*** (11.6 s vs
  8.5 s): per-tensor GPU dequant (~398 tensors) costs more than the bytes saved.
- **Biggest external lever is not software**: our GPU link trains **x4 @ Gen4**
  while the co-tenant's identical card is **x16**. A PCIe x8/x16 slot would cut
  encode ~3×. The transfer path (page cache + H2D) is validated as the right
  shape by comparison with the neighbour engine (mmap page cache, no `mlock`).

## 8. Testing strategy

`tests/` = `t1_arch` (oracle), `t2_loading`, `t3_golden`, `unit` (seekers,
streamer, rope, compile, gguf, server, setup, profiling, quantize_te, …).
169 pass, 8 skip (skips are GPU/heavy marks). Fast tests run CPU-only.

## 9. Known limitations & explicit review targets

These are the places we expect a fresh expert to find a better way. Ordered by
estimated payoff.

**9.1 Concurrency / serving.** Single CUDA context, single worker thread, one
request at a time; results base64 in an unbounded in-memory dict. No `n=…`
batching across requests, no continuous batching, no dynamic-resolution
scheduling, no priority/backpressure, no max-queue. For multi-user serving this
is the largest architectural gap. *Questions:* bounded queue + backpressure?
drop/reject policy? result store with TTL/spill? multi-stream or MPS to overlap
encode(PCIe-bound) with denoise(GPU-bound)?

**9.2 Streaming has no prefetch / async.** `NaiveBlockStreamer` materialises each
streamed block synchronously inside the forward, so on the streaming path H2D is
serialised with compute. On an x16 card the pin set usually fits and this rarely
fires, but for small-VRAM it's the whole story. *Questions:* double-buffered
prefetch on a side stream? async H2D overlapping the pin-set compute? Is a CUDA
graph or `cudaMemcpyAsync` ring worth it vs the compile work already done?

**9.3 The Q8 result may be an implementation artifact, not a fundamental wall.**
`GgufSeeker.get()` dequantises per tensor (np.copy → H2D → dequant → cast) — ~398
dispatches/gen. A **fused dequant-GEMM** (CUTLASS/Triton/int8) would very likely
change the verdict. *Question:* is a fused int8 path worth building, given it
also threatens the bit-exactness principle? Where should lossy live?

**9.4 Bit-exactness constraint.** Default path matches `diffusers` exactly. This
blocks several optimisations (KV cache is explicitly out because it changes ULPs
in reduced precision). *Question:* is exact-match the right default vs
"differentiable-from-reference within a tolerance," and would a fast path that
is *reproducibly* different (documented, A/B-gated) be acceptable?

**9.5 No KV cache.** Transformer scope is prefill-only, no KV cache, no LoRA, no
gradient checkpointing. For repeated prompts, prefix caching of the **text
conditioning** could be near-free (the MMDiT recomputes the text segment every
step and every CFG branch). *Question:* is conditioning/prefix caching a clean
win that preserves the image-token math?

**9.6 Security & ops.** The API has **no authentication, no API key, no CORS
policy** and binds `0.0.0.0` by default; job results (arbitrary user images) live
in RAM; `/dashboard` is open. Disk is not reserved before download (the setup
gate checks size, but a mid-download fill isn't guarded). No request size/step
caps beyond `--max-size`. *Questions:* is this intended to be
loopback/trusted-network-only, and if not, where does auth live? Result store
lifecycle? DoS surface on `n` / resolution / steps?

**9.7 Page-cache pre-warm edge cases.** `prefault()` decides on a single
`MemAvailable` sample at load; a co-tenant that grows *after* startup can evict
the pre-warmed pages (safe, but silently back to cold). It reads the **whole**
TE file (including the ~1.5 GB unused vision/lm_head region). *Questions:*
re-prefault on a schedule / on-demand? Prefault only the remapped/used key
ranges instead of the whole file (the seekable ranges are known)?

**9.8 Error handling / recovery.** Decode failure triggers a transformer
re-pin wrapped in a broad `except` (`qwen_image21_pipeline.py:529`); compiled
decode failure silently falls back to eager. VRAM budget is heuristic
(`_PIN_HEADROOM_BYTES = 3.5 GB`). *Questions:* cleaner OOM recovery + retry;
auto-`--max-size`/pin-set from live free VRAM instead of a hand-set budget.

**9.9 Reproducibility surface.** CPU generator seeded per request; but any ULP
change (`--compile`, different GPU/arch, cuDNN/flash versions) changes pixels.
*Question:* do we need a per-response "engine fingerprint" for supportability?

## 10. Configuration (key flags)
`--gpu --host --port --dtype --vram-budget-gb --ram-budget-gb --no-stream
--steps --cfg-scale --negative-prompt --max-size --compile
--compile-transformer --te-quant {bf16,q8} --no-prewarm-te
--te-prewarm-headroom-gb --profile --profile-size --profile-out`

## 11. File map
```
server/        HTTP API, SSE, dashboard, job queue (app.py, jobs.py, __main__.py)
setup/         hardware scan, requirements gate, download, run-script (guided CLI)
engine/
  loader.py    from-disk → meta model + seeker + streamer wiring
  qwen_image21_pipeline.py  T2I pipeline (generate, encode, denoise, decode)
  models/qwen_image21/transformer.py  MMDiT (attention, rope, norm, ffn)
  models/text_encoder/qwen3vl.py      Qwen3-VL text tower
  models/vae/  sampler/               VAE, flow-match Euler sampler
  io/          seekers (safetensors/gguf), warm/prefault, gguf writer
  runtime/     NaiveBlockStreamer (pin set + streaming), profiling
tools/         quantize_te.py, bench_ab.py (PSNR A/B gate)
catalog/       models.yaml, tiers.yaml
tests/         t1_arch (oracle), t2_loading, t3_golden, unit
```
