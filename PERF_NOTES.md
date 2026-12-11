# Darlun perf log — owl (2× RTX 3090, co-tenant strata holds ~36 GB RAM)

Fixed config: turbo, 1024px, 8 steps, cfg 1.0, GPU 1 (x4), stream=True,
`--vram-budget-gb 20.03 --ram-budget-gb 18.49`, `--profile`. GPU 1 clean.

## Baselines (wall-clock)

| Config | encode | denoise | decode | total |
|---|---|---|---|---|
| eager, no strata (RAM warm) | 3.1 | 6.3 | 8.8 | 18.2 |
| + VAE decode compile (`--compile`) | 3.1 | 6.3 | 0.8 | ~10.6 (RAM free) |
| co-tenant, adaptive warm skip | 8.5–10.6* | 6.3 | 0.7 | 15.6 |

\* encode is NVMe-stream-bound (TE can't stay resident); it swings 6.6–10.6s
with page-cache state. This is the **floor** with strata at 36 GB and ~5.6 GB
MemFree — warming the 17.5 GB bf16 TE would swap and harm strata.

## Findings

- **Denoise ≈ hardware floor.** 1024/8-step/32-block/4100-token bf16 ≈ 530
  TFLOP; 3090 ~70–100 TFLOPS achievable → ~5–7s. GEMM-bound (cuBLAS at peak),
  so `torch.compile` has nothing to fuse. Block-level `_run_blocks` compile ran
  clean (no fallback) and gave **no** speedup → confirms roofline. Only lower
  levers: fewer steps, lower res, faster GPU, or sub-8-bit GEMM (parked).
- **Decode solved.** VAE decode 8.8 → 0.7–1.3s via `--compile` (not GEMM-bound).
- **Encode is the last lever**, and only via fewer bytes read = Q8_0 text
  encoder (strata-safe: no extra RAM, no touching strata). RISK: shifts cost to
  per-generation CPU dequant; must measure, not assume.

## Q8_0 text encoder (opt-in `--te-quant q8`)

- bf16 TE 17.53 GB → **10.48 GB** Q8 (embed_tokens + lm_head kept lossless;
  lm_head/visual are dropped by the converter since the TE never loads them →
  the *streamed* used set is smaller still).
- Converter is streaming (one tensor live) → safe on the RAM-bound box.
- Two configs to measure: (A) packed streamed from NVMe + CPU dequant (warm
  skipped at ram-budget 18.5); (B) packed warmed into owned RAM (9 GB fits where
  17.5 didn't) + CPU dequant. Winner = whichever clears the ~8.5s bf16 floor
  without a perceptible image change (`tools/bench_ab`).

## Parked / rejected
- Turn swap off: cannot speed generation and risks OOM-killing strata (5.4 GB
  already swapped, 5.6 GB free). Rejected.
- Opportunistic partial warm: warming anonymous RAM past MemFree forces reclaim
  → swap → harms strata. Rejected; the conservative skip stays.
- INT8 W8A8, tensor parallel, fused Q8 GEMM, gpu-unlock, prefix KV: dropped by
  the operator.
