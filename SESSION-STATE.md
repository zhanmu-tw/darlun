# FLASH session state — pause point (Dec 14 2026)

## Where we are
M2 (SDXL-Lightning e2e on owl GPU1). Two correctness bugs found & fixed today:

1. **Scheduler bug (FIXED, committed 4927b23, pushed)**: `denoise()` in
   `src/darlun/engine/models/sdxl/pipeline.py` reassigned `latents` to the
   `scale_model_input` output, then passed that *scaled* tensor to
   `scheduler.step()` — which must operate on the raw sample. Trajectory
   collapsed (final latent std 0.079 instead of ~0.58) → washed/black images.
   Fix: separate `model_input` var; `step()` gets raw `latents`. Verified on
   owl: lat42 std=0.576, lat43 std=0.591, seed-sensitive, no NaN.

2. **fp16 VAE NaN (FIXED, commit pending confirmation)**: fp16 SDXL VAE decode
   overflows → NaN → all-zero/black image. Fix: load VAE weights as fp32
   (upcast from fp16 checkpoint, ~+170MB VRAM, fine on 3090) + cast latent to
   VAE dtype in `decode()`. Matches diffusers practice (VAE stays fp32).

## In-flight when paused
- Background shell job: commit+push of the fp32-VAE fix, `git pull` on
  owl:/opt/darlun, then run `/tmp/fix_probe.py` on GPU1. Check its output for
  `[img42] mean/std` — expect a real image (std >> 0, not 0.00).
  Shell ID: sh_27414dd86001C, output file under
  ~/.local/share/opencode/shell/7a1188c12d0be5bd2d60f189af50914d84d077c3/

## Resume checklist (in order)
1. Confirm fix_probe result (non-black, seed-divergent images). If still bad:
   compare against diffusers reference pipeline output (gold standard).
2. Save a generated PNG to disk + eyeball it (scp from owl).
3. Re-run e2e test: `CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m pytest
   tests/gpu/test_sdxl_e2e.py -q -s` — determinism + different-seed checks
   should now pass; RSS assertion still expected to fail (budget decision).
4. RSS budget decision needed from operator (steady ~1747MB VmRSS vs 1GB
   ceiling; floor is torch-stack ~900MB + ~800MB one-time CUDA warmup, zero
   growth after). Propose: renegotiate ceiling to measured floor + zero-growth
   guarantee, or attempt reductions.
5. FLASH-PLAN.md §11 measurement log: p50=0.678s (pre-fix; re-measure post-fix
   — fp32 VAE decode will add a bit), staged RSS breakdown, VRAM ~9.1GB,
   hub 2.7.0 CAS cache layout, owl CDN stall + relay workaround, plus today's
   two bug fixes.
6. CLI smoke: `flash "a purple cat…" --quality fast`; API smoke: `flash api`
   + curl /health, /generate, /v1/images/generations. M2 exit.
7. Run local unit tests (.venv, CPU) before any push; keep owl synced via
   `sudo -u jd bash -lc "cd /opt/darlun && git pull --ff-only && .venv/bin/pip install -e ."`.

## Key facts
- owl ops: `ssh owl` lands as `agent`; repo owned by jd → all repo ops via
  `sudo -u jd bash -lc "..."`. HF_HOME=/opt/darlun/models/hf. GPU pinned to
  GPU1 (CUDA_VISIBLE_DEVICES=1); GPU0 = LLM co-tenant, never disturb.
- Local HEAD before pause: the fp32-VAE commit (pushed in background job —
  verify with `git log --oneline -3` locally).
- Probes live at owl:/tmp/{seed_probe,vae_probe,wash_probe,traj_probe,side_probe,iso_probe,fix_probe}.py
  (copies at /tmp/opencode/ locally).
- e2e test currently has pixel-diff diagnostics on determinism failure
  (test_sdxl_e2e.py:73-77) and asserts different-seed → different PNG (:83).
- 124 unit tests green locally and on owl (as of HEAD 9e83d21 era; re-run
  after today's pipeline changes).