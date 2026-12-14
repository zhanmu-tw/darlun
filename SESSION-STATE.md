# DARLUN session state — pause point (Dec 14 2026)

## Where we are
M2 complete & green. Container build in flight on owl.

- **Engine**: SDXL-Lightning 4-step e2e on owl GPU1 — 3/3 pass. p50 0.853s
  warm (target ≤3s), VRAM peak 10.7GB, determinism bit-exact intra-process,
  RSS flat after warmup (floor ~1.83GB; budget renegotiated: 2048MB hard +
  zero-growth-after-warmup — details FLASH-PLAN.md §11).
- **Both M2 correctness bugs fixed**: scheduler-on-scaled-input (`4927b23`),
  fp16 VAE NaN → fp32 VAE (`8060d53`).
- **App renamed DARLUN** on all user-facing surfaces (`d062fed`); FLASH
  survives only as engine prose + spec/plan filenames.
- **Container** (`131c76b`): Dockerfile (cuda12.6-runtime, torch 2.14.1+cu126
  one-resolve pin), boot-download entrypoint (DARLUN_* env, HF_TOKEN flows),
  compose pins GPU1, weights on /models volume. First owl build: green.
- **Dashboard rewired** (`941e173`): jobs.py from history, /v1/images/jobs*,
  /dashboard + SSE, VRAM/RSS/cache cards, edit UI dropped. `phase_cb` hook in
  `generate_timed` feeds the progress bar. 136 unit tests green.

## In-flight when paused
- owl background job: GPU e2e re-run (post-dashboard pull) + docker rebuild
  with `941e173`. Check the notification, then run the DOCKER.md §8 checklist.

## Resume checklist (in order)
1. owl: confirm rebuild green → `sudo docker compose up -d` in /opt/darlun →
   DOCKER.md §8 checklist (health, /generate, shim, dashboard, determinism,
   RSS flat, GPU0 untouched, restart-caching).
2. M3: nunchaku W4A4 probe on sm_86 — THE open feasibility question for
   FLUX (bf16 ≈6s misses 3s). FLUX VAE needs operator HF token (gated repo).
3. Nice-to-have: cross-process determinism test (intra-process only so far).

## Ops cheat-sheet
- owl repo ops: `ssh owl 'sudo -u jd bash -lc "cd /opt/darlun && …"'`
- weights cache: `HF_HOME=/opt/darlun/models/hf`; GPU pin `CUDA_VISIBLE_DEVICES=1`
- GPU0 = Qwen4-35B INT6 co-tenant — never touch.
- local venv `.venv` = CPU torch; unit tests run there pre-push.