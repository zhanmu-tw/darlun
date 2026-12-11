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

## Q8_0 text encoder (opt-in `--te-quant q8`) — NEGATIVE on this box

- bf16 TE 17.53 GB → 10.48 GB Q8 file; *streamed used set* 15.14 → 8.63 GB
  (embed_tokens kept lossless; lm_head/visual dropped by the converter).
- Measured encode with `--te-quant q8`: **11.58s — SLOWER than bf16 (~8.5s).**
  Why: each generation `GgufSeeker.get()` does packed `np.copy` → H2D → GPU
  dequant → cast, per tensor × ~398 tensors. That per-tensor overhead (~6.8s)
  exceeds the ~3.7s of NVMe bytes saved, and peak VRAM rose 22.99 → 23.35 GB
  (tight on 24 GB). Warming the packed bytes needs ~8.6 GB owned RAM vs ~5.6 GB
  free → swap/strata risk, not available.
- Verdict: keep the code (isolated, tested, opt-in, default unaffected) but it
  is **not** faster here and is not recommended. It could only win on a box that
  is NVMe-bound *and* has no faster warm path *and* cheaper dequant — not owl.

## Where this leaves us (co-tenant, strata holds ~36 GB)

| phase | time | state |
|---|---|---|
| encode | ~8.5s | NVMe floor — TE can't stay resident; Q8 didn't beat it |
| denoise| ~6.3s | 3090 compute roofline — GEMM-bound, compile can't help |
| decode | ~0.7s | solved (VAE `--compile`) |
| total  | **~15.5s** | from 18.2s eager baseline |

Both remaining phases are at physical floors **given the hard constraint**
(don't touch strata / don't over-commit RAM). Further gains require strata
freeing RAM (encode) or sub-8-bit GEMM / fewer steps / lower res (denoise).


## Parked / rejected
- Turn swap off: cannot speed generation and risks OOM-killing strata (5.4 GB
  already swapped, 5.6 GB free). Rejected.
- Opportunistic partial warm: warming anonymous RAM past MemFree forces reclaim
  → swap → harms strata. Rejected; the conservative skip stays.
- INT8 W8A8, tensor parallel, fused Q8 GEMM, gpu-unlock, prefix KV: dropped by
  the operator.
