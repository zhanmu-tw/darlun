# DARLUN

**A single-GPU text-to-image engine for latency.** One card. Everything
resident in VRAM. Sub-3-second images. Zero tolerance for system RAM.

DARLUN loads a distilled model (FLUX.1-schnell 4-step, SDXL-Lightning, SANA)
entirely into one 24GB GPU on first run — streaming weights from disk/HF
straight into a VRAM arena, never staging a full file through host memory —
then serves images with ~zero PCIe traffic and a host-RAM watchdog that
aborts rather than pressure a co-tenant. It exists for boxes that already
serve an LLM: the engine's host footprint is a **correctness property**, and
`GET /health` proves it on every call.

| constraint | value |
|---|---|
| GPU | 1× RTX 3090 (24GB, sm_86) — refuses other cards at startup |
| Host RAM (steady) | RssAnon ≤ 2GB hard (abort); **zero growth after warmup**. VmRSS informational — counts reclaimable page-cache |
| Host RAM (load) | ≤ 2GB transient, chunk-streamed |
| PCIe during denoise | ~0 bytes/step (weights never leave VRAM) |
| Latency target | p50 ≤ 3s, p95 ≤ 4s @ 1024², 4 steps, warm |
| Determinism | same seed + prompt → identical image |

## Quickstart

```bash
pip install -e .
darlun "a purple cat wearing a tiny top hat"         # → darlun-<ts>.png
darlun "..." --quality fast                           # SDXL-Lightning tier
darlun serve --port 8080                              # HTTP server + dashboard
```

Defaults worth knowing: the engine runs **8 denoise steps** (`DARLUN_STEPS`,
off the 4-step distilled schedule — there's latency headroom under the 4s
budget; set `DARLUN_STEPS=4` for the exact ByteDance recipe). Terse prompts
like `"a banana"` produce weak geometry from a guidance-free distilled model;
opt into a quality tag with `DARLUN_PROMPT_ENHANCE=on` (off by default).

HTTP: `POST /generate` {prompt, params} → PNG · `GET /health` → resident
model, VRAM, host RSS, last step time. An OpenAI-compatible
`/v1/images/generations` shim and the dashboard ship with the server (M2/M4).

Every run emits JSONL (spec §9): phase breakdown (encode/denoise/decode/
overhead), per-step times, VRAM peak, `host_rss_mb`, `pcie_mb_per_step`.

## Status

Under active rebuild — the previous Qwen-Image/FLUX.3 streaming engines are
gone (git history is the archive). Milestones, measurements, and the full
design live in **[FLASH-PLAN.md](FLASH-PLAN.md)**. Runtime deps are lean by
design; `diffusers` supplies the model *definitions* (hybrid runtime — DARLUN
owns the loop, loading, quant, cache, watchdog, and API).

## License

MIT — see [LICENSE](LICENSE). Model weights remain under their upstream
licenses; each catalog entry records its own.