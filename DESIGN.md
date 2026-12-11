# QI Engine — Design Document

> **Working name:** QI Engine (Qwen Image Engine). Final name is an open question (§12).
> **Status:** Draft v1 — for review before implementation starts.
> **One-liner:** A drop-in image generation & editing server for Qwen self-hosters on small GPUs. Clone, run one setup script (or one `docker run`), get an OpenAI-compatible endpoint your agent / OpenWebUI / MCP client can call. No ComfyUI, no node graphs, no manual model wrangling.

---

## 1. Vision & Positioning

People who self-host Qwen LLMs (via Ollama, vLLM, llama.cpp) already have an OpenAI-compatible
endpoint on their box. What they *don't* have is image generation: the options today are
ComfyUI (heavy, node-graph workflows, its own server semantics) or raw diffusers scripts
(requirement archaeology, model-format puzzles, VRAM OOMs on consumer cards).

**QI Engine fills that gap for the ≤8 GB VRAM crowd** — the same people who bought a small
NVIDIA card and a lot of system RAM:

|                  | ComfyUI           | Raw diffusers        | WeeLLM (library)     | **QI Engine**              |
| ---------------- | ----------------- | -------------------- | -------------------- | -------------------------- |
| Setup            | heavy, manual     | manual               | pip + CLI flags      | **one script / one image** |
| Interface        | node graphs       | your own code        | Python API           | **OpenAI Images API + MCP**|
| Small-VRAM story | partial offload   | OOM                  | layer streaming      | **layer streaming, tuned** |
| Maintenance burden on user | high    | high                 | medium               | **zero**                   |

**Differentiators vs. WeeLLM** (the closest prior art):

1. **Server, not library.** WeeLLM has no HTTP mode at all. We ship the endpoint.
2. **Guided setup with hardware-aware recommendations** (Strata pattern): detect GPU/RAM/disk,
   recommend models and quantizations that fit, idempotent first-run, instant re-runs.
3. **Curated catalog** — not 40 models, but *what actually works well on ≤8 GB*, with honest
   expected timings per hardware tier shown at selection time.
4. **Own engine end-to-end** — including model math — for full control of streaming
   boundaries, quantization, and future fused kernels. Correctness is guaranteed by a
   diffusers-based *test oracle* (dev-only dependency, never imported at runtime).
5. **Qwen-family first**: Qwen-Image, Qwen-Image-Edit, Qwen-Image 2.1. The audience is Qwen
   self-hosters; the flagship models are Qwen models.

### Non-goals (v1)

- AMD / Apple Silicon / CPU inference (NVIDIA CUDA only; architecture leaves room, code doesn't promise)
- Multi-GPU
- Video generation (WeeLLM-style video streaming is a v2+ candidate)
- Training / fine-tuning tooling
- A web UI of our own (OpenWebUI *is* the UI; we integrate, not compete)

---

## 2. Target User & Hardware

**Primary:** Qwen LLM self-hoster, NVIDIA ≤8 GB VRAM (RTX 3050/3060/4060 class), 16–32 GB
system RAM, NVMe SSD. Runs on the same box as their LLM endpoint.

**Secondary:** 12–24 GB cards (models fit with less streaming; quality bf16 paths become
practical), and people who just want `docker run` reproducibility.

**Hardware detection drives everything.** The setup script and the catalog's recommendation
engine key off:

- GPU model + VRAM (`nvidia-smi` / NVML)
- System RAM (streaming cache quality scales with it)
- Disk type + free space (NVMe strongly recommended; spinning disk ⇒ streaming is painful)
- Driver / CUDA version

### Memory math (why ≤8 GB works at all)

Qwen-Image: 20B params, 60 joint transformer blocks, ~40.9 GB in bf16 across 9 shards.

| Format | Transformer size | Per block (60) | Bytes streamed per denoise step (no pinning) |
| ------ | ---------------: | -------------: | -------------------------------------------: |
| bf16 safetensors | ~40.9 GB | ~680 MB | ~40.9 GB |
| Q8_0 GGUF | ~21 GB | ~350 MB | ~21 GB |
| Q4_K_M GGUF | ~12 GB | ~200 MB | ~12 GB |

On an 8 GB card, ~5.5 GB is usable for pinned blocks after activations/VAE/embeddings:
**~8 blocks pinned (bf16) or ~28 blocks (Q4)**. The rest streams. With the model cached in
system RAM (Q4's 12 GB fits a 16–32 GB box), streaming runs at RAM bandwidth (~20–40 GB/s)
instead of NVMe (~5–7 GB/s) — a 3–6× speed factor. **RAM cache is the single biggest lever
after quantization**, so the catalog defaults to `Q4_K_M + RAM cache` on ≤8 GB cards and
offers bf16 as the "quality purist with 64 GB RAM" option.

Qwen-Image 2.1 is smaller: 32 joint blocks (plus a fused `img_mlp.gate_up` weight that must
be split into gate/proj on load). Qwen-Image-Edit shares the backbone with edit conditioning.

---

## 3. System Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  CLIENTS                                                           │
│  OpenWebUI (native) · MCP clients (Claude Code/Desktop, OpenCode)  │
│  curl / any OpenAI SDK · agents                                    │
└──────────────┬─────────────────────────────┬───────────────────────┘
               │ HTTP (OpenAI Images API)    │ MCP (stdio or streamable HTTP)
┌──────────────▼─────────────────────────────▼───────────────────────┐
│  PRODUCT LAYER                                                     │
│  server/     FastAPI app: /v1/images/*, jobs, /v1/models, /health   │
│  mcp/        MCP server wrapping the same engine in-process          │
│  setup.sh    guided install (Strata pattern) · Dockerfile            │
│  catalog/    models.yaml — curated, hardware-tiered, quant-aware     │
└──────────────┬─────────────────────────────────────────────────────┘
               │ EngineBackend interface (load, generate, edit, unload)
┌──────────────▼─────────────────────────────────────────────────────┐
│  ENGINE (ours, end-to-end)                                          │
│                                                                     │
│  models/       qwen_image/  transformer (60-block MMDiT, 2.1: 32)   │
│                text_encoder/  Qwen2.5-VL LLM part (no vision tower) │
│                vae/  Wan-family KL-VAE, native flat checkpoint fmt  │
│                sampler/  flow-matching Euler + true CFG             │
│                                                                     │
│  runtime/      placement  meta-device init, resident vs streamed    │
│                scheduler  ★ pin set · prefetch pipeline · eviction  │
│                budget     VRAM/RAM accounting, runtime calibration  │
│                                                                     │
│  io/           seekers   safetensors mmap (disk/RAM), GGUF reader   │
│                dequant   Q4_K/Q5_K/Q6_K/Q8_0 → bf16 (torch v1,      │
│                          Triton kernels later)                      │
│                keymaps   original-checkpoint → our-module mappings  │
│                                                                     │
│  harness/      correctness oracle (DEV-ONLY deps: diffusers,        │
│                transformers) — synthetic arch tests, golden images  │
└─────────────────────────────────────────────────────────────────────┘
```

**Runtime dependencies (the product a user installs):** `torch`, `safetensors`, `tokenizers`,
`numpy`, `Pillow`, plus the GGUF reader. **Dev/test-only extras:** `diffusers`, `transformers`,
`accelerate` — used exclusively by the correctness oracle, never imported by the serving path.
This keeps the shipped surface small and honest about what we own.

---

## 4. Engine Design — Model Math (owned)

We implement every model ourselves. Each implementation is written against two sources of
truth: the published architecture (HF config + paper/repo) and the diffusers oracle during
development. The oracle is *how we stay correct without diffusers at runtime*.

### 4.1 Qwen-Image transformer (`models/qwen_image/`)

- **Topology:** patch embed → timestep/text embedding → 60 joint MMDiT blocks → norm_out → proj_out
- **Joint block:** AdaLN-style modulation from timestep embedding; joint self-attention over
  concatenated image+text token stream; separate image MLP and text MLP (SwiGLU); residual gates
- **Positional:** RoPE for image tokens (2D axial layout) — exact recipe verified against oracle
- **Resident-on-GPU tensors:** `img_in`, `norm_out`, `proj_out`, `time_text_embed` (small)
- **Streamed tensors:** `transformer_blocks.0..59`, one block at a time
- **Variants:**
  - `qwen_image` — 60 blocks (original)
  - `qwen_image_21` — 32 blocks; `img_mlp.gate_up.weight` fused → split into `gate_layer`/`proj`
    on load; any other 2.1 deltas captured during M4 via oracle diff
  - `qwen_image_edit` — same backbone + reference-image conditioning (token-stream concat with
    positional shift; recipe verified in M4)
- **Checkpoint formats:** original HF diffusers-format safetensors shards (primary),
  ComfyUI GGUF (secondary; keymap strips `model.diffusion_model.` prefix)

### 4.2 Text encoder (`models/text_encoder/`)

- Qwen2.5-VL-7B **LLM decoder only** — no vision tower (t2i and edit both condition on text;
  reference images go through the VAE, not the text encoder)
- Components: token embeddings, decoder layers (GQA attention, RoPE, RMSNorm, SwiGLU), final norm
- Hidden-state extraction recipe (which layer's output feeds the transformer's cross-context)
  verified against oracle in M0
- Tokenizer: `tokenizers` library reading the repo's `tokenizer.json` — no `transformers` dep
- **Streaming profile:** runs once per prompt (embeddings cached across steps) ⇒ naive
  sequential streaming is fine; no prefetch sophistication needed. Optionally pinned to CPU RAM
  to free VRAM for the transformer.

### 4.3 VAE (`models/vae/`)

- Wan-family KL-VAE, 16 latent channels, 8× spatial downsampling
- Implemented **natively in the original flat checkpoint format** (`conv1.*`, `encoder.middle.N.*`,
  gamma/beta RMS norms) — no diffusers-format keymap layer needed; that mapping knowledge is
  documented in WeeLLM's `qwen_image_vae.py` keymap and used only by the oracle
- Encoder: resident (~few hundred MB) — used by edit/inpaint paths
- Decode: resident; chunked/tiled decode available for low-VRAM safety at high resolutions

### 4.4 Sampler (`models/sampler/`)

- Flow-matching Euler scheduler with sigma shift (RectFlow recipe from the Qwen-Image release)
- True classifier-free guidance (batch-doubled) when `guidance_scale > 1.0`; single pass otherwise
- Distilled-step support (4-step turbo schedules) for later catalog entries

### 4.5 Correctness oracle (the de-risking strategy)

Owning the math means owning correctness. Three test tiers, cheapest first:

| Tier | What | Where it runs | Catches |
| ---- | ---- | ------------- | ------- |
| **T1 — Synthetic architecture** | Random-weight *small* configs (e.g. 2 blocks, hidden 256); our forward vs diffusers forward, identical inputs | **CPU, any dev machine** — no GPU, no 40 GB downloads | Structural bugs: wrong shapes, norm placement, attention masking, RoPE, modulation order |
| **T2 — Weight loading** | Real shards: key coverage, shape match, keymap correctness, GGUF dequant error bounds | Any machine with disk | Loading bugs, silent truncation, dequant drift |
| **T3 — End-to-end golden** | Full pipeline, real weights, fixed seed: our engine vs diffusers reference pipeline | GPU machine (contributor's or CI GPU) | Numerical drift in the composed system |

**Key invariant:** streaming moves tensors between devices but executes identical ops — so
streamed output must be **bit-identical to full-resident bf16 output**. Any deviation is a bug,
full stop. (GGUF paths get a documented tolerance band vs. their bf16 originals, measured in T2/T3.)
Golden images + hashes are committed for regression.

T1 runs on CPU with tiny configs — meaning **the entire math layer is verifiable on this
dev box** (no GPU) before anyone touches real weights.

---

## 5. Engine Design — Streaming Runtime (owned)

### 5.1 Placement & seekers (`io/`, `runtime/`)

- Models instantiate on PyTorch's **meta device** (zero memory), then tensors are placed:
  resident keys → VRAM at load; streamed keys → fetched on demand
- **Seekers** abstract the weight source: `DiskSeeker` (safetensors mmap, NVMe), `RamSeeker`
  (whole-tensor or whole-model cache in system RAM), `GgufSeeker` (parse + dequant on the fly)
- **Dequant:** pure-PyTorch Q4_K/Q5_K/Q6_K/Q8_0 → bf16 in v1 (correct, portable); Triton
  fused dequant kernels are a v2 optimization once the pure path is proven
- **Keymaps** translate original-checkpoint naming → our module naming (small; we define the
  canonical names, so this layer is thinner than WeeLLM's)

### 5.2 Scheduler — the heart (`runtime/scheduler.py`)

Per denoise step, blocks are processed in order. The scheduler maintains:

- **Pin set:** blocks that live permanently in VRAM (greedy fill: largest blocks first within
  budget; re-evaluated after load and after activation-memory calibration)
- **Prefetch pipeline:** while block *i* computes on the default stream, block *i+1* is
  DMA'd RAM→VRAM on a side stream (double-buffered; triple-buffered if budget allows).
  Prefetch launches overlap with compute ⇒ disk/RAM latency hidden
- **Eviction:** post-block hook frees VRAM of blocks no longer needed when over budget
  (evict-to-meta, not evict-to-CPU — RAM cache is the seeker's job)
- **Budget calibration:** measure real activation memory during the first step; adjust pin set
  dynamically (activations vary with resolution)
- **Failure modes:** NVMe slower than compute ⇒ prefetch can't keep up ⇒ degrade gracefully
  (synchronous fetch, warn in logs); RAM cache miss ⇒ stream from disk

### 5.3 Performance targets (acceptance criteria)

| Hardware | Model | Target |
| -------- | ----- | ------ |
| 8 GB VRAM + 32 GB RAM + NVMe | Qwen-Image, Q4_K_M, 10 steps | **≤ 5 min/image** |
| same | Qwen-Image, bf16, 10 steps (RAM-cached) | ≤ 8 min/image |
| 8 GB + 16 GB RAM | Qwen-Image, Q4_K_M, 10 steps | ≤ 8 min/image |
| any tier | SDXL-class (later) | ≤ 2 min/image |

(Reference points: WeeLLM on a 4 GB RTX 3050 does Qwen-Image 10 steps in ~795 s, SDXL 20 steps
in ~120 s. Our targets assume better I/O overlap + RAM caching; validate in M2 and adjust.)

---

## 6. Product Layer

### 6.1 Catalog (`catalog/models.yaml`)

Curated, hardware-tiered. Schema per entry:

```yaml
- id: qwen-image-q4
  display: "Qwen-Image (Q4_K_M)"
  family: qwen_image            # selects engine model module
  capabilities: [t2i]
  sources:
    transformer: <HF repo + glob>
    text_encoder: <HF repo>
    vae: <HF repo>
  quant: q4_k_m                 # or bf16
  ram_cache_gb: 13              # recommended RAM-cache size
  defaults: {steps: 10, guidance: 2.5, resolution: 1024}
  fit:
    vram_min_gb: 4              # hard floor with streaming
    vram_recommended_gb: 8
    ram_recommended_gb: 32
  expected_time:                # honest timings, per tier
    "8gb": "~4 min / 10 steps"
    "4gb": "~13 min / 10 steps"
```

Initial catalog (≤8 GB tier, in priority order):

1. **Qwen-Image Q4_K_M** — flagship t2i, best text rendering
2. **Qwen-Image-Edit Q4_K_M** — editing with reference images
3. **Qwen-Image 2.1** — smaller (32 blocks), faster on the same hardware
4. bf16 variants of the above — for RAM-rich machines
5. (M6+) Z-Image-Turbo, SDXL — catalog breadth beyond the Qwen family

### 6.2 Server API (`server/`)

FastAPI. **OpenAI Images API compatible** — that's what makes OpenWebUI and every SDK work
for free — with documented superset extensions:

```
POST /v1/images/generations     prompt, model, size, n, seed, negative_prompt,
                                response_format=b64_json,
                                + steps, guidance_scale (documented extras)
POST /v1/images/edits           OpenAI spec (image[], mask, prompt) + reference-image
                                superset for Qwen-Image-Edit / Kontext-style models
POST /v1/images/jobs            async: returns {job_id} immediately (long generations
                                would blow MCP/HTTP timeouts if synchronous)
GET  /v1/images/jobs/{id}       status: queued | encoding | denoising (step x/y) | done | failed
GET  /v1/images/jobs/{id}/events  SSE stream for progress
GET  /v1/models                 catalog listing (OpenAI-compatible discovery)
GET  /v1/system                 detected hardware + recommendations (setup re-uses this)
GET  /health
```

- **Sync endpoints block** for OpenWebUI (which tolerates long waits) but internally use the
  job queue; **async endpoints** are the recommended path for agents/MCP
- **Queue semantics:** single model resident at a time on ≤8 GB cards ⇒ requests serialize;
  jobs persist in memory + optional SQLite (survive restarts); per-job progress events
- **Auth:** optional `--api-key` (bearer), off by default on loopback

### 6.3 MCP integration (`mcp/`)

A stdio MCP server (installable via `uvx`/`pip`, one-line client config) exposing:

```
list_models()            → catalog with hardware-fit notes
generate_image(prompt, model?, size?, steps?, seed?, negative?)  → image content block
edit_image(prompt, images[], model?, ...)                       → image content block
```

- Calls the engine **in-process** (single-user box) or the HTTP API (remote server mode)
- Returns images as **MCP image content blocks** — Claude literally sees the image in
  conversation. This is the demo that sells the project.
- Long generations: the MCP tool polls the job queue internally and streams progress as MCP
  notifications where the client supports it; tool-level timeout stays configurable
- Setup script prints the exact client config JSON to paste (Claude Desktop, Claude Code,
  OpenCode, OpenWebUI's MCP settings)

### 6.4 Client integration paths (OpenWebUI)

OpenWebUI reaches an image engine through **two distinct mechanisms**, differing in
*who decides to make the request* and *where the knowledge of our engine lives*.
Both hit the same engine and job queue; we ship both surfaces.

**Path A — native image generation (OpenAI-compatible connection).**
An admin adds a connection under **Settings → Images & Videos**: connection type
"OpenAI compatible", base URL `http://<box>:<port>/v1`, optional API key — and the
instance needs the `ENABLE_IMAGE_GENERATION` env flag on. OpenWebUI discovers our
catalog via `GET /v1/models`, then image requests go **directly** to
`POST /v1/images/generations`. The chat LLM is *not in the loop*: OpenWebUI treats
text chat and image creation as different model endpoints. The knowledge of our
engine lives entirely in **the admin's configuration** — it's a dumb, direct HTTP call.

```
user triggers image gen → OpenWebUI ──POST /v1/images/generations──▶ QI Engine
                          (LLM not involved)
```

**Path B — agentic / LLM-triggered (MCP tool).**
Our MCP server is registered as a tool server; the user asks Qwen in chat to make an
image; **the LLM decides** to emit a `generate_image(...)` tool call; OpenWebUI's
backend dispatcher routes that call to our MCP server, which calls the engine and
returns the image as the tool result. The knowledge lives in **the tool schema in the
LLM's context** plus the model's own reasoning — so Path B only works reliably if the
user's LLM has solid native tool-calling (a documented caveat, not a bug we can fix).

```
user: "make an image of a fox" → Qwen decides → tool call
  → OpenWebUI dispatcher → QI Engine MCP server → image → back to chat
```

|                 | Path A (Images API)       | Path B (MCP tool)          |
| --------------- | ------------------------- | -------------------------- |
| Triggered by    | user, via image feature   | LLM, via tool call         |
| "Knows" engine via | admin-configured URL   | tool schema in LLM context |
| LLM involved?   | No                        | Yes (needs tool-calling)   |
| Setup effort    | paste one URL             | register MCP server        |
| Best for        | deterministic "make X"    | agents, edits, multi-step  |

Consequences for the implementation:

- `GET /v1/models` must list catalog entries in OpenAI shape; if the OpenWebUI build
  in use requires an explicit Model ID on the connection (discovery behavior varies by
  version), the setup script prints that value too.
- The setup script prints **exact** Settings → Images & Videos values (connection type,
  base URL, model ID, API key) plus the `ENABLE_IMAGE_GENERATION` reminder for Path A,
  and the MCP client config JSON for Path B.
- Path A is the zero-friction default; Path B is the powerful-but-fragile one.

### 6.5 Setup script (`setup.sh` + `qi_setup.py`) — Strata patterns

```
./setup.sh                # first run: guided; later runs: straight to server
./setup.sh --check        # hardware report only
./setup.sh --yes          # recommended answers, no questions
./setup.sh --docker       # or: build/run the container instead
```

Flow (idempotent — every step skipped if already done):

1. **Check:** NVIDIA GPU + driver + VRAM, system RAM, disk type/space, Python ≥3.10 (installs
   via apt/dnf if missing, asks for sudo — Strata pattern); NVMe detection with a warning if absent.
   **Python probe gotcha (hit during M0 on a stock box):** Debian/Ubuntu `python3` often lacks
   `ensurepip`, so plain `python3 -m venv` fails half-way. Use Strata's `ok_py` probe
   (`import venv, ensurepip` before attempting), then fall back in order: user-scope `uv`
   (no sudo; `uv venv` doesn't need ensurepip) → `apt install python3-venv` (asks sudo) →
   Strata-style pinned standalone Python download
2. **Ask** (defaults = recommendations from step 1):
   - Model: curated list filtered by detected VRAM tier, each with size + expected time
   - Quant: Q4_K_M recommended when RAM < 48 GB; bf16 offered when RAM allows
   - Port, API key (optional), bare-metal vs Docker
3. **Install:** venv + pinned deps (or pull Docker image)
4. **Download:** model files from HF, resumable, into a shared `models/` dir (content-addressed
   by repo+revision; multiple catalog entries can share text encoder/VAE downloads)
5. **Launch:** write `run.sh`, start server, print health check + integration snippets:
   exact OpenWebUI **Settings → Images & Videos** values (connection type, base URL, model ID,
   API key) with the `ENABLE_IMAGE_GENERATION` reminder (Path A), MCP client config JSON
   (Path B), and one curl example

Re-running skips everything completed; `--setup` re-enters the question flow (change model).

### 6.6 Docker

- `Dockerfile`: CUDA base + pinned deps + server code; models on a named volume;
  first-run download or pre-mounted `models/`
- `docker-compose.yml`: one service, GPU reserved, volume + port + env for API key
- Same catalog, same API, same MCP story (MCP client talks to the container's HTTP port)
- Image size discipline: slim CUDA base, no dev extras, multi-stage build

---

## 7. Repository Structure

```
qi-engine/
├── README.md               # quickstart: clone → setup.sh → integrate
├── DESIGN.md               # this document
├── LICENSE                 # MIT (proposed)
├── setup.sh                # entry point (Strata pattern)
├── qi_setup.py             # guided flow implementation
│                           # NOTE: NOT named setup.py — setuptools executes a root
│                           # setup.py during build hooks (hit during M0: the stub's
│                           # exit(1) broke `pip install -e .`)
├── Dockerfile
├── docker-compose.yml
├── catalog/
│   ├── models.yaml
│   └── tiers.yaml          # hardware-tier definitions & recommendation rules
├── src/qi/
│   ├── engine/
│   │   ├── models/         # qwen_image/, text_encoder/, vae/, sampler/
│   │   ├── runtime/        # placement, scheduler, budget
│   │   ├── io/             # seekers, dequant, keymaps
│   │   └── pipeline.py     # encode → denoise → decode orchestration
│   ├── server/             # FastAPI app, jobs, queue
│   ├── mcp/                # MCP server (stdio + optional streamable HTTP)
│   ├── catalog/            # catalog loading, hardware detection, recommendations
│   └── harness/            # correctness oracle (dev extras: diffusers, transformers)
├── tests/
│   ├── t1_arch/            # synthetic random-weight oracle tests (CPU)
│   ├── t2_loading/         # keymap/shape/dequant tests
│   ├── t3_golden/          # end-to-end golden images (GPU, optional CI)
│   └── unit/               # scheduler, budget, seekers, API
└── docs/
    ├── INTEGRATION.md      # OpenWebUI + MCP + curl recipes
    └── HARDWARE.md         # tier guidance, RAM/NVMe notes
```

Python ≥3.10, `uv`-friendly (Strata uses uv on NixOS; we support both pip-venv and uv).

---

## 8. Milestones

Vertical slices — every milestone ends with something demonstrable.

### M0 — Oracle-verified model definitions (CPU, this dev box) — ✅ COMPLETE 2026-12-11
Repo scaffold, CI (T1 tests), and our implementations of: Qwen-Image transformer,
Qwen2.5-VL text-encoder LLM part, Wan-family VAE, flow-match sampler + true CFG.
**Acceptance:** T1 synthetic tests green vs diffusers oracle on CPU; T2 keymap/loading tests
green against real shard headers (no full download needed for most).

**Status:** 36/36 tests green — transformer, text encoder, VAE, scheduler, and the FULL
pipeline are bit-exact vs diffusers 0.43 / transformers 5.27 oracles on CPU (tiny aligned
configs, identity keymaps, forced MATH SDPA backend). T2's real-shard-header check folds
into M1 (real weights land there anyway). Notable verified details: pipeline passes
`timestep/1000` (sigma) to the transformer; true-CFG uses per-token norm rescale;
latent denorm is `z / (1/std) + mean` in latents dtype; schedule = linspace(1, 1/steps) +
exponential time shift (dynamic mu) + terminal stretch to 0.02.

### M1 — First pixels (GPU machine)
Real Qwen-Image bf16 end-to-end, full-resident on a big GPU and naive synchronous streaming
on ≤8 GB. Golden images captured vs diffusers reference.
**Acceptance:** T3 golden test passes (bit-identical streamed vs resident); an image on an
8 GB card, however slow.

### M2 — The scheduler (★ the engine's heart)
Pin set, double-buffered async prefetch, eviction, RAM cache, budget calibration.
**Acceptance:** performance targets in §5.3 met on 8 GB + 32 GB RAM + NVMe; output
bit-identical to M1 (streaming must not change numerics).

### M3 — Quantization
GGUF seeker + pure-torch Q4_K/Q5_K/Q8_0 dequant; catalog Q4 entries; dequant error bounds.
**Acceptance:** Q4 path within tolerance of bf16 (T2/T3); I/O-bound step time drops ~3× vs bf16
when RAM-cached.

### M4 — Edit + 2.1
Qwen-Image-Edit conditioning (reference images through VAE into the token stream),
Qwen-Image 2.1 (32 blocks, gate_up split), `/v1/images/edits` superset.
**Acceptance:** edit golden tests vs oracle; 2.1 T1-verified; edit API works end-to-end.

### M5 — Product (can start in parallel from M1 against a stub backend)
Server (OpenAI Images + jobs + SSE), setup.sh guided flow, Dockerfile/compose, MCP server,
integration docs.
**Acceptance — the demo:** fresh machine → `git clone` → `./setup.sh` → OpenWebUI generates an
image; an MCP client generates an image Claude can see. Both without reading anything but the README.

### M6 — Breadth & polish (ongoing)
Z-Image-Turbo / SDXL catalog entries, LoRA streaming, Triton dequant kernels, hardware-tier
ranking in setup, multi-model hot-swap.

---

## 9. Risks & Mitigations

| Risk | Severity | Mitigation |
| ---- | -------- | ---------- |
| Own math ⇒ silent numerical bugs | High | T1/T2/T3 oracle tiers; bit-identical streaming invariant; golden hashes in CI |
| Scope creep (WeeLLM has 40 models; we'd chase all) | High | Catalog discipline: Qwen family first; new models need an oracle-verified module + golden test to enter the catalog |
| ≤8 GB speed expectations vs. reality | Medium | Honest `expected_time` per tier in catalog + setup; async jobs so clients don't time out |
| Upstream Qwen variants (2.2, edit-v2, ...) | Medium | Model registry keyed by config.json; each variant = new module + oracle verification, not a fork of the engine |
| Single-maintainer bus factor on a big engine | Medium | Small runtime dep surface; vertical slices always shippable; harness makes the codebase testable by others |
| NVMe-less machines stream painfully | Low | Detection + warning in setup; RAM-cache-first policy; catalog marks disk requirements |
| diffusers oracle drifts (their Qwen-Image changes) | Low | Pin oracle version in dev extras; golden images recorded against pinned version |

---

## 10. Development Environment Notes

- **This dev box:** no GPU, 3.8 GB RAM ⇒ M0 (T1 CPU tests, tiny configs) and all product-layer
  work (server, setup, catalog, MCP, Docker build) are fully doable here. M1+ needs a GPU
  machine (contributor hardware or GPU CI runner); the test matrix documents what runs where.
- **GPU test access:** the user's ≤8 GB card is the primary target and the M1/M2 acceptance box.

## 11. Licensing

- Project: **MIT** (proposed — matches WeeLLM, Strata, diffusers; maximizes adoption for a
  self-hosted tool)
- Model weights: per their upstream licenses (Qwen-Image is Apache-2.0; edit/2.1 variants
  verified per-repo at catalog time; catalog records license per entry)

## 12. Open Questions

1. **Name** — "QI Engine" is a placeholder (the workspace folder is `QIEngine`). Alternatives
   to consider: something evoking small-footprint + Qwen + images. Decide before repo creation.
2. **Repo host** — GitHub org vs personal account; CI choice (GitHub Actions; GPU runner story
   for T3 — local manual runs first, GPU CI later).
3. **Python floor** — 3.10 (widest) vs 3.12 ( Strata's standalone-Python trick works there).
   Proposal: 3.10 floor, test on 3.10/3.12/3.13.
4. **MCP transport** — stdio only for v1 (maximum client compatibility), streamable HTTP
   later if remote-server MCP demand appears.
5. **Async job persistence** — in-memory only for v1, SQLite later? (Proposal: in-memory +
   graceful 410 on restart; SQLite if users complain.)
6. **Flagship demo priority** — Path A (OpenWebUI image feature) or Path B (agent generating
   via MCP)? Affects which integration gets polished first at M5. Current assumption: Path A
   is the default demo (zero-friction, no LLM-quality dependency); Path B follows as the
   agentic showcase.