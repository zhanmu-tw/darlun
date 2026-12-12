# KLEIN-PLAN.md — FLUX.3 Image Klein engine for Darlun

> Scoping verdict + architecture spec + port plan. **Status: SCOPED — GO.**
> This is a handoff doc: implement engine #2 (FLUX.3) on top of the existing
> Darlun I/O / streaming / serving platform, bit-exact against diffusers.

---

## 0. Verdict (TL;DR)

Build **FLUX.3 Image Klein** as Darlun's second engine, distilled checkpoint
first. It is a **capability play, not a speed play** — it adds image editing,
multi-reference (up to 10 images), and bounding-box layout control, plus 4K and
strong text rendering, which the current Qwen-Image-2.1 T2I engine lacks.

Two findings that make it a *good* fit rather than a risky one:

1. **Lighter than the current engine.** Transformer ~5.6B + Qwen3-VL-4B text
   encoder (~4B) + small VAE ≈ **9.6B params**, vs Qwen-Image-2.1's ~7B
   transformer + 8B TE ≈ 15B. Diffusers-measured bf16 peak ≈ 18.8–20.7 GiB.
2. **The hard primitives already exist in this repo.** Real-form RoPE
   (`rope_real`), affine QK-RMSNorm (`_RMSNorm`), fused SwiGLU
   (`SwiGLUFeedForward`), and the Qwen3-VL text encoder (`qwen3vl.py`) all map
   onto FLUX.3's pieces.

---

## 1. What to build / hard constraints

| item | value |
|---|---|
| Target (first) | `black-forest-labs/flux-3-image-klein` (time-step distilled, **16 steps, no CFG**) |
| Target (later) | `black-forest-labs/flux-3-image-klein-base` (50 steps, CFG) |
| License | **FLUX Kommunity License** — free commercial < $5M/yr revenue. NOT Apache/MIT. Surface in catalog `license`. |
| Repo access | **Gated** (401 without auth). `download_model` must pass `token=True` and handle license acceptance. |
| Weights format | Single-file `model.safetensors` + `config.json` + `manifest.json` (diffusers **ModularPipeline** format), plus `variants/{fp8r,nvfp4}`. NOT the classic `transformer/`-`text_encoder/`-`vae/` folder layout. |
| Oracle reference | diffusers **`main`** branch (`Flux3Transformer2DModel`, `ModularPipeline`, `Flux3AutoBlocks`). Bleeding-edge → **pin a commit**. |

Do **not** port classic FLUX.1 (double-stream, T5-XXL+CLIP-L, 12B) — FLUX.3 is
a different architecture with a Qwen3-VL text encoder; that is the whole reason
it's cheaper for this codebase.

---

## 2. Reference sources (read these first)

- Diffusers transformer: `src/diffusers/models/transformers/transformer_flux3.py`
- Diffusers VAE: `src/diffusers/models/autoencoders/autoencoder_kl_flux2.py`
- RoPE / timestep helpers: `src/diffusers/models/embeddings.py`
  (`Timesteps`, `TimestepEmbedding`, `get_1d_rotary_pos_embed`, `apply_rotary_emb`)
- Modular pipeline blocks / text-encoder wrapper / scheduler: locate under
  `src/diffusers/modular_pipelines/` and `src/diffusers/schedulers/` (FLUX.3
  scheduler, time shift 6.93)
- Architecture overview: HF blog "Welcome FLUX.3 Image Klein in Diffusers"
  (`https://huggingface.co/blog/flux-3`)

---

## 3. Architecture spec (from diffusers `main` source)

### 3.1 Transformer — `Flux3Transformer2DModel`

Config (constructor defaults = the distilled klein checkpoint, except
`flow_map` which is `True` for distilled / `False` for base):

```
in_channels        = 128        # packed latent tokens (32 latent ch × 2×2 patch)
cond_in_channels   = 128        # reference-image tokens (same packing)
num_layers         = 5          # per-mode blocks
num_single_layers  = 28         # joint blocks
attention_head_dim = 128
num_attention_heads= 24         # → inner_dim = 3072
joint_attention_dim= 20480      # 8 × 2560 (stacked Qwen3-VL layers)
timestep_channels  = 256
mlp_ratio          = 3.0
axes_dims_rope     = (32, 32, 32, 32)   # 4D (t, h, w, l), 128 total = head_dim
rope_theta         = 10000
eps                = 1e-6
flow_map           = True (distilled) / False (base)
```

Module tree (this is the streaming + tensor-name map):

```
pos_embed                          # Flux3PosEmbed — real RoPE, NO parameters
time_proj                          # Timesteps (flip_sin_to_cos=True, downscale_freq_shift=0)
timestep_embedder                  # TimestepEmbedding(256→3072, no bias)
target_timestep_embedder           # TimestepEmbedding(256→3072) — flow_map only
early_stream_modulations.{image,image_cond,txt}   # Flux3Modulation: Linear(3072→9216)
single_stream_modulations.{image,image_cond,txt}  # Flux3Modulation: Linear(3072→9216)
x_embedders.{image,image_cond}     # Linear(128→3072, no bias)
context_embedder                   # Linear(20480→3072, no bias)
mode_blocks.image.{0..4}           # 5 × Flux3ModeTransformerBlock
mode_blocks.image_cond.{0..4}      # 5 × (edit path only)
txt_mode_blocks.{0..4}             # 5 ×
single_transformer_blocks.{0..27}  # 28 × Flux3SingleTransformerBlock
norm_out                           # Flux3AdaLayerNorm (scale + SHIFT)
proj_out                           # Linear(3072→128, no bias)
```

Forward signature:

```python
forward(hidden_states,            # (B, img_seq, 128) noisy image tokens
        encoder_hidden_states,    # (B, txt_seq, 20480) stacked Qwen3-VL hidden states
        timestep,                 # (B,) in [0,1]
        img_ids,                  # (img_seq, 4)  position ids (t,h,w,l)
        txt_ids,                  # (txt_seq, 4)
        image_cond_hidden_states, # (B, cond_seq, 128) | None  (edit/i2i)
        image_cond_ids,           # (cond_seq, 4) | None
        target_timestep)          # (B,) | None — flow_map only
```

Forward flow (must be replicated exactly):

1. **Per-token timestep embedding.** `image_temb = timestep_embedder(time_proj(t*1000))`,
   `zero_temb = timestep_embedder(time_proj(0))`. For `flow_map`, add
   `target_temb = target_timestep_embedder(time_proj(target_t*1000))` to both.
   Image tokens use `image_temb`, text/ref tokens use `zero_temb`.
2. **Text.** `txt_mod = silu(zero_temb)` → early+single modulation →
   `context_embedder(encoder_hidden_states)`; `txt_rotary = pos_embed(txt_ids)`.
3. **Image.** `img_mod = silu(image_temb)` → early+single modulation →
   `x_embedders["image"](hidden_states)`; `img_rotary = pos_embed(img_ids)`.
4. **(Optional) reference images** — same pattern, `image_cond` mode, `zero_temb`.
5. **Per-mode blocks** (each mode self-attends within itself, bidirectional):
   `txt_mode_blocks` → `mode_blocks.image` → `mode_blocks.image_cond`.
6. **Joint blocks** over `[text | image | ref]` (fully bidirectional, no causal
   mask): 28 × `Flux3SingleTransformerBlock`.
7. **Output.** Keep only the image tokens (`content_states[:, :image_seq_len]`),
   `norm_out(·, image_temb)` then `proj_out`.

Block internals (the deltas vs the existing Qwen transformer):

- **Parallel attention + FFN** (NOT serial): `h = norm(x); h = (1+scale)*h + shift;
  out = attn(h) + ffn(h); return x + gate*out`.
- `Flux3ModeTransformerBlock`: single mode, one modulation set.
- `Flux3SingleTransformerBlock`: concatenates `[norm(encoder_hidden), norm(content)]`,
  one joint attention+FFN, then **splits** output back into text/content with
  separate per-token modulation (`temb_mod` for content, `temb_mod_context` for text).
- `Flux3Attention`: `to_q/k/v` bias=False; `norm_q/norm_k = nn.RMSNorm(dim_head,
  elementwise_affine=True)` applied on `query.float()`/`key.float()`; RoPE via
  `apply_rotary_emb(..., sequence_dim=1)`; `to_out = [Linear(no bias), Dropout(0)]`.
  **No causal mask anywhere** → `attn_mask=None` (flash backend).
- `Flux3FeedForward`: `linear_in(dim→2*inner)`, SwiGLU (`silu(x[..., :half]) * x[..., half:]`),
  `linear_out(inner→dim)`. `mlp_ratio=3.0` → inner 9216.
- `Flux3Modulation`: `Linear(dim→3*dim)` → `(shift, scale, gate)`.
- `Flux3AdaLayerNorm`: `silu` + `Linear(dim→2*dim)` → `norm(x)*(1+scale) + shift`
  (note: HAS a shift term, unlike Qwen-Image-2.1's scale-only `AdaLayerNormContinuous`).
- `Flux3PosEmbed`: 4-axis real RoPE. For each axis, `get_1d_rotary_pos_embed(
  axes_dim[i], ids[..., i], theta, repeat_interleave_real=True, use_real=True,
  freqs_dtype=float64)`; concat all axes → `(cos, sin)`. Port these helpers exactly;
  do **not** reuse the Qwen 3-axis `QwenImage21Rope` construction.

### 3.2 VAE — `AutoencoderKLFlux2`

Standard SD-style KL VAE (NOT the Wan RGBA family):

```
in/out_channels     = 3
latent_channels     = 32
down/up_block_types = 4 × (Down/Up)EncoderBlock2D  → 3 downsamples = 8× compression
block_out_channels  = (128, 256, 512, 512)
layers_per_block    = 2
act_fn              = silu
norm_num_groups     = 32
use_quant_conv / use_post_quant_conv = True
mid_block_add_attention = True
patch_size          = (2, 2)
```

Patch packing (pipeline-level, but `self.bn` lives on the VAE module):
`2×2` spatial patch of the 32-channel latent → 128-channel token, passed through
`BatchNorm2d(128, affine=False, track_running_stats=True)` (a plain nn.BatchNorm2d).

### 3.3 Text encoder — Qwen3-VL-4B-Instruct

- Reuse `engine/models/text_encoder/qwen3vl.py` primitives (RMSNorm, Attention,
  MLP, RotaryEmbedding) but **the 4B config**: `hidden_size=2560`, 36 layers,
  `intermediate_size`/heads from the checkpoint config.
- **Output convention is NEW**: read hidden states of **layers 4, 8, …, 32**
  (8 layers), stack → `8 × 2560 = 20480` per token, then `context_embedder`
  projects to 3072. This is a multi-depth feature extraction, NOT the
  "pre-final-norm" single-state convention used by Qwen-Image-2.1.
- Prompt is padded to a multiple of 80 tokens.

### 3.4 Sampler

Flow-matching Euler, **time shift 6.93**, `timesteps = sigma * 1000`. Distilled =
16 steps no CFG; base = 50 steps + CFG (guidance embedded via a "guider", no
two-forward `neg + s*(pos-neg)`). Add a FLUX.3 shift path to
`engine/models/sampler/flow_match_euler.py` (no Qwen terminal-stretch).

### 3.5 Pipeline glue (T2I)

`encode → pack/noise → loop(transformer) → unpack → decode`. No true-CFG on the
distilled path. Layout/multi-ref are later milestones (the transformer already
supports `image_cond_*`; the pipeline just needs to wire it).

---

## 4. Darlun integration map

**Reuse as-is (architecture-agnostic platform):**

- `engine/io/seekers.py` (safetensors + `RemappedSeeker` + warm/prefault)
- `engine/io/gguf_seeker.py` / `gguf.py` / `gguf_writer.py`
- `engine/runtime/streamer.py` (`NaiveBlockStreamer`)
- `engine/runtime/profiling.py`, `harness/compare.py`
- `server/` (app.py, jobs.py — already `family`-parameterized)
- `setup/` + `catalog/`, `tools/bench_ab.py`

**New per FLUX.3:**

```
engine/models/flux/transformer.py        # Flux3Transformer2DModel (+ blocks, pos_embed, mod)
engine/models/text_encoder/qwen3vl_flux3.py  # or extend qwen3vl.py: 4B config + 8-layer stack + projection
engine/models/vae/flux2_vae.py           # AutoencoderKLFlux2 + patch pack/unpack + BatchNorm
engine/models/sampler/flux3_schedule.py  # flow-match Euler, shift 6.93
engine/flux3_pipeline.py                 # encode → denoise → decode (guidance-embedded)
engine/loader.py                         # load_flux3_* + single-file/modular keymap + gated download
tests/t1_arch/test_flux3_*.py            # oracle tests vs diffusers (tiny random weights)
catalog/models.yaml                      # FLUX.3 entry (license: flux-kommunity)
```

---

## 5. Streaming plan (`NaiveBlockStreamer`)

Stream prefixes for the FLUX.3 transformer (pass as a tuple; the streamer's
`_is_block` matches `prefix + <digit>` and `named_modules()` preserves
`ModuleDict`/`ModuleList` order — verify the nested `ModuleDict` names match):

```
"mode_blocks.image.",        # 5 blocks
"mode_blocks.image_cond.",   # 5 blocks (edit path)
"txt_mode_blocks.",          # 5 blocks
"single_transformer_blocks." # 28 blocks
```

Resident (non-streamed): `context_embedder` (20480×3072 = 62.9M, keep hot),
`x_embedders`, all `*_modulations`, `timestep_embedder`(+`target_`), `norm_out`,
`proj_out`, and `pos_embed` (no params). Pin set sized from `vram_budget_bytes`
as today. The image_cond blocks only stream when `image_cond_*` is present.

---

## 6. Milestones (ordered, each with its test)

1. **M0 — Reference spike.** Get gated access, `pip install` a pinned diffusers
   `main` commit, load `Flux3Transformer2DModel` + `ModularPipeline` on tiny
   random weights, run a forward, capture golden outputs + the real
   `config.json`/`manifest.json`. *Exit:* exact checkpoint config + tensor-name
   map confirmed (verify `num_layers=5`, `num_single_layers=28`, `heads=24`,
   `flow_map`).
2. **M1 — VAE.** Port `AutoencoderKLFlux2` + patch pack/unpack + BatchNorm.
   *Test:* `tests/t1_arch/test_flux3_vae.py` bit-exact vs diffusers.
3. **M2 — Text encoder.** Qwen3-VL-4B + 8-layer stack + projection.
   *Test:* `test_flux3_text_encoder.py`.
4. **M3 — Transformer.** The big one (two-stage, parallel attn+FFN, 4D RoPE,
   per-token modulation, flow-map). *Test:* `test_flux3_transformer.py`.
5. **M4 — Sampler + pipeline.** `flux3_schedule.py` + `flux3_pipeline.py`.
   *Test:* `test_flux3_pipeline.py` (T2I bit-exact) + `t3_golden/test_flux3_streaming_golden.py`
   (streaming == resident).
6. **M5 — Loader/catalog/setup.** Single-file modular keymap, gated download
   (`token=True`), catalog entry with `license: flux-kommunity`.
7. **M6 — Cross-model comparison.** Side-by-side gallery (one job per model,
   same prompt) + optional CLIP/aesthetic score. Note: `bench_ab` PSNR is
   *within-architecture* only; it is NOT a valid FLUX-vs-Qwen quality metric.

---

## 7. Bit-exactness & testing strategy

- Follow the existing `tests/t1_arch` pattern: tiny random weights, compare
  bit-for-bit against diffusers `main` on CPU, `use_kv_cache` off where it
  applies.
- **Pin the diffusers commit** in a comment/`requirements` note — `main` moves.
- `fp8r`/`nvfp4` are lossy → A/B-gated via `tools/bench_ab.py` (PSNR), never the
  default.
- Streaming invariant: streaming == resident (same ops, same weights).

---

## 8. Open unknowns (resolve in M0)

- Exact checkpoint `config.json`/`manifest.json` (gated) — confirm layer/head
  counts and `flow_map`.
- The diffusers modular text-encoder wrapper (how the 8 Qwen3-VL layers are
  extracted) — read the modular blocks under `src/diffusers/modular_pipelines/`.
- The FLUX.3 scheduler class name + exact shift math (6.93).

---

## 9. Acceptance criteria

- [ ] Distilled T2I 1024² bit-exact vs diffusers `main` (pinned commit) on tiny weights.
- [ ] Streaming golden passes (streaming == resident).
- [ ] `POST /v1/images/generations` returns a FLUX.3 image via the existing API (`family="flux3"`).
- [ ] Catalog shows `license: flux-kommunity`; gated download works with `token=True`.
- [ ] Side-by-side FLUX-vs-Qwen gallery renders in the dashboard.
