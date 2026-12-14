# DOCKER.md — FLASH container plan

Goal: a single Docker image that, given one GPU and an env var, downloads the
model weights on first run and serves the FLASH engine (HTTP API + dashboard).
qengine-style: **environment selects the model**, everything else is sane
defaults. This is the packaging step that turns the working M2 engine into
something an operator can `docker run`.

Status: **plan** (not yet built). Engine/server/download are done (M2); this
doc lists exactly what packaging adds and the few decisions it needs.

---

## 0. Readiness — what we have vs what's missing

| piece | state |
|---|---|
| Engine (SDXL-Lightning, 4-step, 0.85s, deterministic) | ✅ done, validated on owl GPU1 |
| HTTP server (`/health`, `/generate`, `/v1/models`, `/v1/images/generations`) | ✅ done |
| First-run weight download (catalog → HF, retry + sha256) | ✅ done |
| Model selection | ⚠️ CLI flags only — needs **env-var** wiring |
| Dashboard | ❌ missing (M4). Old one rewirable from git `c660c90~1` |
| Dockerfile / entrypoint / compose | ❌ none exist |
| CLI `--api` with no prompt | ❌ bug: `prompt` is `nargs="+"` (required) |

**Naming:** the shippable model is `sdxl-lightning` (SDXL-Lightning 4-step).
`flux-schnell` is M3 (registry raises `EngineNotBuilt`); `sana` is stretch.
The catalog `quality_map` maps `high → flux-schnell`, so the container must
default `DARLUN_MODEL=sdxl-lightning` explicitly — do **not** default to
`QUALITY=high` until M3 lands.

---

## 1. Environment variables (the qengine-style knob)

Precedence: **CLI flag > env var > default.** The entrypoint maps env → CLI
flags, so `docker run -e DARLUN_MODEL=... darlun` "just works" and a bare
`darlun ...` still behaves. (The app is **DARLUN**; *FLASH* is the engine it
runs. The `darlun` CLI is the user-facing command — `flash` stays as an alias.)

| env | CLI | default | meaning |
|---|---|---|---|
| `DARLUN_MODEL` | `--model` | `sdxl-lightning` | engine model (only built one today) |
| `DARLUN_VARIANT` | `--variant` | per-model (fp16) | weight variant |
| `DARLUN_QUALITY` | `--quality` | — | tier→model, used only if `DARLUN_MODEL` unset |
| `DARLUN_STEPS` | `--steps` | `8` | denoise steps (1..8). Runs the 4-step lightning checkpoint off its distilled schedule at 8 for better geometry — there is latency headroom (~1.5s vs the 4s budget). Set `4` for the exact ByteDance distilled schedule. |
| `DARLUN_PROMPT_ENHANCE` | (boundary) | `''` (off) | opt-in prompt enhancement: append a quality tag to terse prompts. `on`/`1` = default suffix, any other string = that literal suffix. |
| `DARLUN_HOST` | `--host` | `0.0.0.0` (container) | bind host |
| `DARLUN_PORT` | `--port` | `8080` | bind port (in-container) |
| `DARLUN_HOST_PORT` | (compose only) | `8080` | host-side published port — change when something else owns 8080 (owl: qengine → 8090) |
| `DARLUN_CACHE_DIR` | `HF_HOME` | `/models/hf` | weights cache root (the volume); entrypoint exports it as `HF_HOME` |
| `DARLUN_METRICS` | `--metrics` | `/models/darlun-metrics.jsonl` | JSONL metrics path |
| `DARLUN_VERIFY` | (entrypoint) | `1` | sha256-verify downloads; `0`/`false`/`no` disables |
| `DARLUN_GPU` | (compose) | `1` | GPU device id handed to the container (`device_ids`); GPU1 on owl, GPU0 = co-tenant |
| `HF_TOKEN` | (huggingface_hub) | — | **optional** HF token → higher rate limits (fewer CDN stalls) + access to gated repos. Standard env var; flows through `download_model` automatically (not a DARLUN-specific name). Empty (compose default) is treated as unset. |
| `CUDA_VISIBLE_DEVICES` | (torch) | set by runtime | torch-level GPU view; normally left to the runtime — `DARLUN_GPU` (compose `device_ids`) is the pin that matters |

All knobs are set from a `.env` file (copy `.env.example`) or the shell; the
compose interpolates each with `${VAR:-default}`, so a bare `docker compose up
-d` works with no edits. See `.env.example` for the full annotated list.

Implementation: a thin `docker/entrypoint.sh` (or the `darlun serve` subcommand
— see §5) translates these into the existing CLI/server calls. No new config
system; env is read once at the boundary.

---

## 2. Weight strategy: volume, not baked-in

Weights stay **out of the image**. The image carries code + torch (~5–6 GB);
weights land on a mounted volume on first run and persist across restarts.

- `download_model()` is already idempotent — it skips files already in the HF
  cache (`try_to_load_from_cache`). Point `HF_HOME` (the entrypoint exports
  `DARLUN_CACHE_DIR` as `HF_HOME`) at the volume and the first run downloads;
  subsequent runs are instant.
- SDXL-Lightning fp16 = ~6.6 GB (17 files). FLUX (M3) would add ~13–20 GB —
  the volume strategy means the image doesn't balloon per model.
- Rejected: pre-downloading weights into the image (giant layers, every model
  change = rebuild, no cache reuse across containers).
- **`HF_TOKEN` (optional):** set it to get higher HF rate limits — the anonymous
  CDN stalls under load are exactly what bit us on owl — and to unlock gated
  repos (the official FLUX VAE in M3 is token-gated). It's the standard
  huggingface_hub env var and flows through `download_model` with no code
  change (`hf_hub_download` reads it when `token=None`). Operators' existing
  `hf auth login` / `HF_TOKEN` carry over as-is.

Volume layout (mirrors owl's working `/opt/darlun/models/hf`):
```
/models/            # volume
  hf/               # HF cache (blobs/ + snapshots/) — set HF_HOME=/models/hf
  darlun-metrics.jsonl
```

---

## 3. Image

Base: `nvidia/cuda:12.6.2-runtime-ubuntu22.04` (3090 = sm_86; torch cu126).
The torch cu126 wheel bundles its CUDA libs, but the cuda base avoids surprises
and matches owl's proven stack.

Sketch (multi-stage not needed — no compile step):
```dockerfile
FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .[server] \
        torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
COPY docker/entrypoint.sh /entrypoint.sh
VOLUME ["/models"]
EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
```
Pin the exact torch build owl validated (2.14.1+cu126) and diffusers
(`>=0.36,<0.44`, validated 0.43.0). Keep `pip --no-cache-dir` to limit layer
size.

---

## 4. Entrypoint logic

```
1. mkdir -p /models
2. export HF_HOME="${DARLUN_CACHE_DIR:-/models/hf}"   # weights cache → volume
3. resolve model = ${DARLUN_MODEL:-sdxl-lightning}
4. proactive download warm-up: darlun's engine downloads on init, so hit it
   once here (python -c download_model(...)) with a clear log line, so a
   failed/stalled pull surfaces in `docker logs` at boot — not a 503 later.
5. exec darlun serve --model $MODEL --variant ... --host $HOST --port $PORT
```
Because the engine downloads on init, a proactive warm-up step makes first-run
download errors visible in `docker logs` instead of a 503 on the first POST.

---

## 5. The `--api`-no-prompt fix (DONE — `1a1b275`)

`cli.py` declared `prompt` as `nargs="+"`, so `--api` (no prompt) was a usage
error. Fixed: `nargs="*"`, prompt validated only in the generation path, and a
`darlun serve` alias for `darlun --api` (readable entrypoint). `flash serve`
works too (alias). Unit-tested (`test_cli.py`).

---

## 6. Dashboard — rewire the old one (decision: M4 path, pulled forward)

The old dashboard is recoverable from git `c660c90~1:src/darlun/server/`:
`app.py` (937 lines — `create_app(pipeline, …)` factory, `_generate` bridge,
`/dashboard` with ~460 lines of inline HTML/JS/CSS, `/dashboard/stream` SSE,
jobs API), `jobs.py` (120 lines, engine-agnostic `JobManager(run_fn)`),
`__main__.py`, and `static/fonts/`.

**Rewire plan (the seam is `_generate` + the pipeline interface):**

1. **`jobs.py` — reuse as-is.** `JobManager` takes a `run_fn(kind, params,
   progress_cb) -> list[b64]`; it's already engine-agnostic. Copy it into
   `src/darlun/server/jobs.py` and wire the new engine's per-step hook
   (`generate_timed` → `step_cb`) into `progress_cb` so the SSE progress bar
   actually reports denoise steps (the old code left this as a TODO).
2. **Extract the dashboard HTML** out of the inline f-string into
   `src/darlun/server/static/dashboard.html` (+ keep the fonts mount). Serve
   via `FileResponse`/`StaticFiles`. Keeps app.py readable and lets the UI be
   edited without touching Python.
3. **Rewire `_generate`** to the new engine: replace the old
   `pipeline.generate(...)`/`pipeline.edit(...)` family branches with a single
   call to `darlun.engine.pipeline.generate_timed(handle.pipeline, prompt,
   seed, steps, width, height, cache=…, step_cb=progress_cb)`. The new engine
   is t2i-only and guidance-free (no cfg_scale / negative_prompt) — drop those
   knobs from the request model and the UI.
4. **Drop the edit endpoints** (`/v1/images/edits*`) — the new engine has no
   `edit()`; advertise capabilities `["t2i"]` only. (Edit returns cleanly as
   "not supported" rather than a broken route.)
5. **Reconcile with the new server.** The current `server/api.py` already has
   `/health`, `/generate`, `/v1/models`, `/v1/images/generations`. Merge the
   old dashboard + jobs/SSE into it around the existing `EngineHandle` (the
   handle already carries pipeline, metrics, watchdog, lock, last). Net: one
   app with the spec endpoints **plus** `/dashboard`, `/dashboard/stream`,
   `/v1/images/jobs*`.
6. **Health/system panels:** feed the dashboard's GPU/RAM tiles from the
   existing `_health()` (RSS, VRAM via `torch.cuda`) + `read_rss_mb`; show only
   the active GPU (the old `active_gpu` filter) so the LLM's card isn't noise.

Scope check: this is the M4 dashboard milestone pulled forward. It's the
largest single piece of the container work; everything else (§3/§4/§5/§7) is
small. Test it against the running engine on owl GPU1 (jobs SSE progress +
dashboard generate round-trip).

---

## 7. docker-compose (GPU pinning + volume)

```yaml
services:
  darlun:
    build: .
    image: darlun:dev
    environment:
      DARLUN_MODEL: sdxl-lightning
      DARLUN_HOST: 0.0.0.0
      DARLUN_PORT: "8080"
      # HF_TOKEN: hf_...        # optional: faster pulls + gated repos
    ports: ["8080:8080"]
    volumes: ["darlun-models:/models"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["1"]        # GPU1 on owl; GPU0 = LLM co-tenant
              capabilities: [gpu]
volumes:
  darlun-models:
```
`device_ids: ["1"]` keeps the engine off GPU0 (the Qwen co-tenant we must not
disturb). On a single-GPU box, drop to `device_ids: ["0"]` or `count: all`.

---

## 8. Build / test checklist — verified on owl, 2026-12-14 (`493c3c3`)

- [x] `docker build -t darlun:dev .`
- [x] `docker compose up` → boot log shows weights resolution (cache hit on
      seeded volume: "weights ready: 17 files", no re-download)
- [x] `curl :8090/health` → model + family + capabilities + VRAM; RSS within
      budget. **Contract revised (`493c3c3`): the 2 GB hard ceiling keys on
      RssAnon** (unreclaimable heap ≈ 1.42GB steady); VmRSS is informational
      (~1.99GB — it counts reclaimable file-cache: weight mmap + lib mappings)
- [x] `curl :8090/generate -d '{"prompt":"a purple cat…","seed":42}'` → PNG
      (mean 125 / std 31.9 — real image)
- [x] `curl :8090/v1/images/generations` (OpenAI shim) → valid b64 PNG
- [x] `/dashboard` renders (SSE `/dashboard/stream` emits state events)
- [x] determinism: seed 42 byte-identical across runs **and across container
      restarts** (sha `c2b87194faa6b541`); seed 7 differs
- [x] RSS flat across generations — sustained 10-gen run: RssAnon 1423MB
      flat, zero watchdog violations, RestartCount 0
- [x] GPU1 used, GPU0 untouched (24010 MiB throughout)
- [x] restart container → weights cached, no re-download; **load phase now
      survives the watchdog** (pre-`493c3c3` the VmRSS-keyed abort killed the
      engine at load: VmRSS 4551–5705MB while RssAnon was 436MB → restart
      loop; fixed by keying the abort on RssAnon)

---

## 9. Decisions (locked) + implementation order

**Locked:**
1. **Naming:** the app is **DARLUN** → config env vars use the `DARLUN_` prefix;
   the `darlun` CLI is the user-facing command (`flash` stays an alias). *FLASH*
   is the engine inside it. (`HF_TOKEN` / `HF_HOME` / `CUDA_VISIBLE_DEVICES`
   stay as the standard upstream names.)
2. **Dashboard:** rewire the old one (M4 path pulled forward) — see §6. Jobs +
   SSE progress + dashboard merged into the new server around `EngineHandle`.
3. **First-run download:** at boot, logged — entrypoint warms the download so
   failures surface in `docker logs`, not a 503 on first request.
4. **`HF_TOKEN`:** supported (optional), standard env var, flows through the
   existing download path unchanged — faster/more-reliable pulls + gated repos.
5. **Model default:** `DARLUN_MODEL=sdxl-lightning` (the only built engine).
   `quality=high → flux-schnell` stays unusable until M3.
6. **Weights:** volume-mounted, not baked into the image.

**Done:** CLI `--api`/`serve` no-prompt fix + `serve` alias (`1a1b275`).

**Open (minor):** Torch pin — match owl exactly (`2.14.1+cu126`, diffusers
`0.43.0`).

**Implementation order:**
1. ~~§5 CLI fix~~ — **done** (`1a1b275`).
2. §1 env wiring — `DARLUN_*` env → argparse defaults (`HF_TOKEN` already
   flows). *the qengine knob*
3. §3/§4 Dockerfile + entrypoint (boot download, GPU-agnostic) → **first runnable container**
4. §7 compose (GPU1 pin + volume) → run on owl, verify API + download
5. §6 dashboard rewire (jobs.py reuse → HTML extract → `_generate` rewire →
   merge into `server/api.py`) → dashboard on the running container
6. §8 full test checklist on owl GPU1 (download, generate, determinism, RSS
   zero-growth, dashboard SSE, GPU0 untouched, restart-cache)