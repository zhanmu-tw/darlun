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
default `FLASH_MODEL=sdxl-lightning` explicitly — do **not** default to
`QUALITY=high` until M3 lands.

---

## 1. Environment variables (the qengine-style knob)

Precedence: **CLI flag > env var > default.** The entrypoint maps env → CLI
flags, so `docker run -e FLASH_MODEL=... flash` "just works" and a bare
`flash ...` still behaves.

| env | CLI | default | meaning |
|---|---|---|---|
| `FLASH_MODEL` | `--model` | `sdxl-lightning` | engine model (only built one today) |
| `FLASH_VARIANT` | `--variant` | per-model (fp16) | weight variant |
| `FLASH_QUALITY` | `--quality` | — | tier→model, used only if `FLASH_MODEL` unset |
| `FLASH_HOST` | `--host` | `0.0.0.0` (container) | bind host |
| `FLASH_PORT` | `--port` | `8080` | bind port |
| `FLASH_CACHE_DIR` | — | `/models/hf` | weights cache root (the volume) |
| `FLASH_METRICS` | `--metrics` | `/models/flash-metrics.jsonl` | JSONL metrics path |
| `FLASH_VERIFY` | — | `1` | sha256-verify downloads |
| `CUDA_VISIBLE_DEVICES` | (torch) | host sets | GPU pinning (GPU1 on owl) |

Implementation: a thin `docker/entrypoint.sh` (or a `flash serve` subcommand —
see §5) translates these into the existing CLI/server calls. No new config
system; env is read once at the boundary.

---

## 2. Weight strategy: volume, not baked-in

Weights stay **out of the image**. The image carries code + torch (~5–6 GB);
weights land on a mounted volume on first run and persist across restarts.

- `download_model()` is already idempotent — it skips files already in the HF
  cache (`try_to_load_from_cache`). Point `HF_HOME`/`FLASH_CACHE_DIR` at the
  volume and the first `run` downloads; subsequent runs are instant.
- SDXL-Lightning fp16 = ~6.6 GB (17 files). FLUX (M3) would add ~13–20 GB —
  the volume strategy means the image doesn't balloon per model.
- Rejected: pre-downloading weights into the image (giant layers, every model
  change = rebuild, no cache reuse across containers).

Volume layout (mirrors owl's working `/opt/darlun/models/hf`):
```
/models/            # volume
  hf/               # HF cache (blobs/ + snapshots/) — set HF_HOME=/models/hf
  flash-metrics.jsonl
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
2. resolve model = ${FLASH_MODEL:-sdxl-lightning}
3. (download happens lazily inside the engine on first generate/health —
   OR proactively: python -c "download_model(...)" so failures surface at
   boot, not on first request. Recommend proactive with a clear log line.)
4. exec flash "<serve>" --model $MODEL --variant ... --host $HOST --port $PORT
```
Because the engine downloads on init, a proactive warm-up step makes first-run
download errors visible in `docker logs` instead of a 503 on the first POST.

---

## 5. The `--api`-no-prompt fix (required)

`cli.py` declares `prompt` as `nargs="+"`, so `flash --api` (no prompt) is a
usage error. Fix: `nargs="*"` and validate prompt presence **only** in the
generation path. Then `flash --api` and the entrypoint work cleanly. (Also
consider a `flash serve` alias for readability — optional.)

---

## 6. Dashboard (the real gap — needs a decision)

The new server has no UI. Two paths:

- **(A) Minimal static dashboard (recommended for the container).** One
  `index.html` served by FastAPI at `/dashboard`: live `/health` (model, RSS,
  VRAM, uptime), a prompt box → `POST /generate` → inline image, and the last
  few JSONL metrics. ~1 file, no new deps, wired to endpoints that already
  exist. Gives "a dashboard" without M4 scope.
- **(B) Rewire the old dashboard (M4 proper).** `git show c660c90~1` has
  `server/app.py` (937 lines: `/dashboard` + `/v1/images/jobs` SSE progress +
  jobs.py) and `static/fonts/`. Restores async jobs + streaming progress but
  is a larger rewiring to the new engine. Decision #4 already earmarks this
  for M4.

Recommend **(A)** now so the container ships with a usable UI; schedule **(B)**
as the M4 dashboard milestone. **← needs your call**

---

## 7. docker-compose (GPU pinning + volume)

```yaml
services:
  flash:
    build: .
    image: flash:dev
    environment:
      FLASH_MODEL: sdxl-lightning
      FLASH_HOST: 0.0.0.0
      FLASH_PORT: "8080"
    ports: ["8080:8080"]
    volumes: ["flash-models:/models"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["1"]        # GPU1 on owl; GPU0 = LLM co-tenant
              capabilities: [gpu]
volumes:
  flash-models:
```
`device_ids: ["1"]` keeps the engine off GPU0 (the Qwen co-tenant we must not
disturb). On a single-GPU box, drop to `device_ids: ["0"]` or `count: all`.

---

## 8. Build / test checklist

- [ ] `docker build -t flash:dev .`
- [ ] `docker compose up` → watch first-run download in `docker logs`
- [ ] `curl :8080/health` → model, RSS within the (renegotiated) 2 GB budget
- [ ] `curl :8080/generate -d '{"prompt":"a purple cat…","seed":42}'` → PNG
- [ ] `curl :8080/v1/images/generations` (OpenAI shim) → b64 image
- [ ] `/dashboard` renders, generate button works
- [ ] determinism: same seed+prompt twice → identical PNG bytes
- [ ] RSS flat across generations (zero-growth guarantee holds in-container)
- [ ] GPU1 used, GPU0 untouched (`nvidia-smi` during a generation)
- [ ] restart container → weights cached, no re-download

---

## 9. Decisions needed

1. **Dashboard scope:** minimal static (A, recommended) vs rewire old (B)?
2. **First-run download:** proactive at boot (recommended, surfaces errors in
   logs) vs lazy on first request?
3. **Serve command:** fix `flash --api` only, or add a `flash serve` alias?
4. **Torch pin:** match owl exactly (2.14.1+cu126) — confirm, or track a
   newer cu126 build?

Once approved, implementation order: §5 CLI fix → §1 env wiring → §6 dashboard
→ §3/§4 Dockerfile+entrypoint → §7 compose → §8 test on owl GPU1.