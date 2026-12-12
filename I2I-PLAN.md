# I2I-PLAN.md — instruction-based image editing for Darlun

> Capability plan + phase state. **Status: Phase 0 + Phase 1 DONE (Klein
> `edit()` live end-to-end, T1 bit-exact).** This is the handoff doc for the
> remaining phases (Qwen-2.1 edit, VRAM re-validation, MCP).

---

## 0. Verdict (TL;DR)

Add **instruction editing** ("add blue flowers to this image", "remove the
woman") to the models we already run — not classic strength-based img2img:

| model | edit mechanism | condition image goes to |
|---|---|---|
| FLUX.3 Klein | VAE latents appended as **reference tokens** (`image_cond_hidden_states` + negative-L position ids) | the VAE only |
| Qwen-Image-2.1 | VAE latents **and** vision-tower embeddings in the TE prompt stream | VAE **and** Qwen3-VL TE |

Klein first because its transformer edit path, VAE encoder and streamer prefix
were already T1-tested — only pipeline glue + server/UI was missing. Qwen-2.1
edit needs a **new Qwen3-VL vision-tower port** (its TE deliberately has none),
hence Phase 2.

Product contract: JSON + base64 images (not OpenAI multipart), `capabilities`
(`["t2i", "edit"]`) advertised on `/health` and `/v1/models`, derived from
`callable(getattr(pipeline, "edit", None))` — capability advertised only when
engine + T1 oracle are green.

---

## 1. Phase state

| phase | scope | status |
|---|---|---|
| **0** | API/product contract: `POST /v1/images/edits` (sync) + `/edits/jobs` (async), `EditRequest`, capability gating, dashboard Edit tab | **DONE** (`server/app.py`, `server/jobs.py`) |
| **1** | Klein `edit()` — pipeline glue over the existing verified pieces + owned preprocessing port | **DONE** (`engine/flux3_pipeline.py`, `engine/image_utils.py`, T1 green) |
| **2** | Qwen-Image-2.1 edit — port the Qwen3-VL **vision tower**, edit chat template, RGBA, `img_shapes` cond-first | TODO (spec §4) |
| **3** | VRAM re-validation with reference tokens + MCP `edit_image` tool | TODO (spec §5) |

### What Phase 1 verified (all bit-exact, tiny random weights, CPU — `tests/t1_arch/test_flux3_edit.py`)

* `engine/image_utils.py` (our owned port of `Flux3ImageProcessor`) vs the
  oracle class: fill mode (canvas ≤ 4 MP rounded to the 16 px grid, reflect
  pad, crop-back box), crop mode (≤ 1 MP, center-crop to the first image's
  size floored to the grid), downscale, RGBA/L conversion.
* Edit latent prep: VAE encode (fp32, `.mode()`) → `patchify_latents` →
  `(z − bn_mean)/bn_std`, with non-default BN stats on both sides.
* Full edit: denoise loop (identical to T2I, cond tokens carried per step) +
  decode (view/permute → BN denorm → unpatchify → VAE) vs the composed oracle
  recipe, for single-ref / padded-ref-crop-back / explicit-size / multi-ref.
* Schedule grid equals `FlowMatchEulerDiscreteScheduler(shift=6.93)` fed the
  same sigmas.

**T1 gotcha (cost a debugging session):** CPU conv/attention kernels differ
between "no SDPA scope" and `sdpa_kernel([MATH])` active — even for the *VAE*.
Both sides of every e2e oracle test must run under the **identical** context
(`no_grad` + MATH), including VAE encode/decode. This applies to future T1
tests (Qwen-2.1 edit included).

---

## 2. API contract (live)

```
POST /v1/images/edits          {"prompt", "images":[b64|data-url, 1..10],
                                "size"?: "WxH", "seed"?, "steps"?}
  -> OpenAI shape {"created", "data":[{"b64_json"}]}   (sync, same queue)
POST /v1/images/edits/jobs     same body -> 202 {"job_id"} (async; SSE + download reuse)
GET  /health, /v1/models       "capabilities": ["t2i"] | ["t2i","edit"]
```

Rules (validated in `tests/unit/test_server.py`):

* 400 `does not support editing` when the loaded model lacks `edit()`.
* 1..10 images; each ≤ 20 MB decoded; must be PIL-readable; ≤ 4096² output.
* Jobs store only `n_images` — base64 payloads never reach job dicts/SSE/UI.
* Output defaults to the reference frame (crop-back); explicit `size` disables
  crop-back (oracle behavior).
* Dashboard: Edit tab appears iff `/health` capabilities include `edit`;
  edit jobs get an `edit` pill in the Recent table.

---

## 3. Klein edit internals (for maintainers)

`DarlunFlux3Pipeline.edit(prompt, images, height=None, width=None,
num_inference_steps=16, seed=None, output_type="pil", progress_cb=None)`:

1. `image_utils.preprocess_reference_images(images, "fill"|"crop")` — fill for
   one reference (keeps it whole, canvas pad + `reference_crop`), crop for
   several (uniform grid size). Returns `(1,3,h,w)` tensors in [−1,1] with the
   **same non-contiguous strides as the oracle** (encode is stride-sensitive).
2. Per reference: VAE encode fp32 `.mode()` → patchify → BN-normalize with
   `bn.running_mean/var` (+ `batch_norm_eps`).
3. Reference tokens `(1, Σhᵢwᵢ, 16)` + ids `_prepare_image_ids(hᵢ, wᵢ, 0.5,
   l_coord=-(1+i))` — the negative L axis separates refs from the target.
4. Generation size: `height/width` or first-ref latent size × 16; explicit
   size ⇒ no crop-back.
5. Shared `_denoise(..., image_cond=(hidden, ids))` — same loop as T2I; the
   cond tensors are passed to the transformer every step (it routes them
   through `mode_blocks.image_cond`). Then `_finish` decodes + crops.

---

## 4. Phase 2 — Qwen-Image-2.1 edit (spec)

Oracle: `.venv/.../diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py`.
The recipe feeds the condition image to BOTH the VAE and the text encoder as
vision context, so the blocker is our TE port (`qwen3vl.py`), which is
text-only by design (verified that way).

Work items, in order:

1. **Vision tower port** (`engine/models/text_encoder/qwen3vl.py`): patch
   embed (Conv3D-style patchify, temporal 2), vision blocks (windowed
   attention + the two deepstack layers), `visual.*` keymap, image-processor
   math (smart-resize to the 28-px grid, `patch_size=14`, merge 2×2).
   T1: oracle `Qwen3VLVisionModel` random-weights, pixel_values →
   image-embeds bit-exact (this is the new math).
2. **Edit chat template**: prompt + image tokens (`<|image_pad|>` slots), the
   `mm_processor_kwargs` min/max-pixel contract, `spatial_merge_size` — T1 vs
   tokenizer output (exact string compare).
3. **RGBA**: the recipe concatenates the RGBA reference as a 4th latent
   channel group alongside noise; `img_shapes` lists the CONDITION image
   first, then the target. Port `_encode_vae_image` (same encode→mode→pack as
   Klein's edit prep but with the Qwen 2D→16ch packing).
4. **KV-cache note**: the oracle encodes cond+prompt in one TE pass; our TE
   must see the same merged sequence — do NOT reuse the T2I cached-prompt path
   for edit without the vision tokens in place.
5. Server/UI: nothing new — `edit()` presence auto-enables the Edit tab; the
   stub + e2e tests mirror the Klein ones.

## 5. Phase 3 — VRAM re-validation + MCP

* Catalog Klein `gpu_working_set_gb: 11.5` was measured **without** reference
  tokens. Re-measure at 1024² with 1 / 5 / 10 refs (ref tokens add attention
  + activation cost: 10 × 4096 extra tokens ≈ 40 % more sequence at 1-ref
  size) and update `fit` + `min_free_vram_gb`; note edit rows in the dashboard
  monitor use the same bar.
* MCP `edit_image` tool (`src/darlun/mcp/`): DESIGN.md/INTEGRATION.md promise
  it; implement as base64 file-in/file-out over the same jobs API (M0 server
  is a stub).

---

## 6. Files touched by Phase 0/1 (orientation)

```
src/darlun/engine/image_utils.py        NEW — owned Flux3ImageProcessor port
src/darlun/engine/flux3_pipeline.py     edit() + shared _denoise/_finish/_decode
src/darlun/server/app.py                edit endpoints, capabilities, Edit tab
src/darlun/server/jobs.py               to_dict masks image payloads
tests/t1_arch/test_flux3_edit.py        NEW — oracle bit-exact (11 tests)
tests/unit/test_server.py               + edit endpoint/capability tests
catalog/models.yaml                     Klein capabilities -> [t2i, edit]
```
