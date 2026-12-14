# DARLUN session state — pause point (Dec 14 2026)

## Where we are
M2 complete & green. **Container verified end-to-end on owl** (checklist
11/11) after fixing the watchdog's abort metric. Next: M3 (FLUX).

- **Engine**: SDXL-Lightning 4-step e2e on owl GPU1 — 3/3 pass. p50 0.853s
  warm (target ≤3s), VRAM peak 10.7GB, determinism bit-exact (intra- *and*
  cross-restart: sha `c2b87194faa6b541`), RSS flat after warmup
  (details FLASH-PLAN.md §11).
- **Both M2 correctness bugs fixed**: scheduler-on-scaled-input (`4927b23`),
  fp16 VAE NaN → fp32 VAE (`8060d53`).
- **App renamed DARLUN** on all user-facing surfaces (`d062fed`); FLASH
  survives only as engine prose + spec/plan filenames.
- **Container** (`131c76b`, compose knobs `9744d51`/`9996b4d`): Dockerfile
  (cuda12.6-runtime, torch 2.14.1+cu126), boot-download entrypoint
  (DARLUN_* env, HF_TOKEN flows), compose pins GPU1, weights on /models
  volume, all knobs via `.env`/shell interpolation. owl: port 8090,
  `.env` has `DARLUN_HOST_PORT=8090`, `DARLUN_GPU=1`.
- **Dashboard rewired** (`941e173`): jobs.py from history, /v1/images/jobs*,
  /dashboard + SSE, VRAM/RSS/cache cards. `phase_cb` hook in
  `generate_timed` feeds the progress bar.
- **Watchdog metric fix (`493c3c3`)** — the container's restart loop was a
  mis-chosen abort metric, not memory growth: hard abort keyed on VmRSS,
  which counts reclaimable file-cache (load-phase weight mmap → VmRSS 5.7GB
  with RssAnon 436MB; steady lib mappings straddled 2048). Now keys on
  **RssAnon ≤ 2048MB hard** (unreclaimable heap = the co-tenant threat);
  VmRSS informational; zero-growth on anon. Verified: load phase survives
  restart, 13 gens (checklist + 10-gen sustained run) zero violations,
  anon 1423MB flat, GPU0 untouched. 138 unit tests green.
- **Quality defaults (this session)** — "malformed banana" was the model, not
  the engine (DARLUN ≡ diffusers reference, PSNR 74.91 dB). Two knobs added:
  `DARLUN_STEPS` (default 8 — runs the 4-step checkpoint off-schedule for
  more detail, ~1.5s total, inside budget) and `DARLUN_PROMPT_ENHANCE`
  (default off — opt-in quality tag for terse prompts). See FLASH-PLAN.md
  §11 "quality defaults". 160 unit tests green.

## Resume checklist (in order)
1. M3: nunchaku W4A4 probe on sm_86 — THE open feasibility question for
   FLUX (bf16 ≈6s misses 3s). FLUX VAE needs operator HF token (gated repo).
2. Nice-to-have: cross-process determinism test (intra-process + restart
   verified; true multi-process cold-start not yet).
3. Nice-to-have: ExitCode=0-on-abort reporting (pre-fix observation, moot
   for false aborts — investigate only if a *real* violation ever fires).

## Ops cheat-sheet
- owl repo ops: `ssh owl 'sudo -u jd bash -lc "cd /opt/darlun && …"'`
- owl docker: `sudo docker compose -f /opt/darlun/docker-compose.yml
  --project-directory /opt/darlun {build,up -d,logs,ps,inspect darlun}`
- owl checklist: `ssh owl 'bash -s' < /tmp/opencode/darlun-checklist.sh`
  (local tmpfs path — never reference /tmp/opencode *on* owl)
- weights cache: container volume `darlun_darlun-models` at /models;
  host `HF_HOME=/opt/darlun/models/hf`; GPU pin via compose `device_ids`
- GPU0 = Qwen4-35B INT6 co-tenant (24010 MiB) — never touch.
- host python3 lacks numpy — use `/opt/darlun/.venv/bin/python`.
- local venv `.venv` = CPU torch; unit tests run there pre-push
  (`.venv/bin/python -m pytest tests/unit -q`).