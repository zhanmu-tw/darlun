"""Model loading: diffusers-format directories -> our modules (DESIGN.md §4, M1).

Layout (official Qwen/Qwen-Image repo, verified diffusers format):

    model_dir/
    ├── transformer/    config.json + diffusion_pytorch_model*.safetensors (+ index)
    ├── text_encoder/   config.json + model*.safetensors (+ index)   [transformers format]
    ├── vae/            config.json + diffusion_pytorch_model.safetensors
    └── tokenizer/      tokenizer.json + tokenizer_config.json (AutoTokenizer)

Keymaps:
- transformer: identity (T1-proven)
- vae: identity (T1-proven)
- text_encoder: checkpoint keys carry a ``model.`` (or ``model.language_model.``)
  prefix plus ``visual.*`` / ``lm_head.*`` entries we skip; prefix style is
  detected from the actual keys, and full coverage of our module's parameters
  is validated at load time.

M1: streaming = meta-construct + NaiveBlockStreamer (naive, synchronous).
``stream=False`` loads fully resident (big-GPU path / testing).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from darlun.engine.io.seekers import RemappedSeeker, SafetensorsSeeker
from darlun.engine.models.qwen_image.transformer import QwenImageTransformer
from darlun.engine.models.text_encoder.qwen25_vl import Qwen2_5VLTextEncoder
from darlun.engine.models.vae.qwen_image_vae import QwenImageVAE
from darlun.engine.runtime.streamer import NaiveBlockStreamer

logger = logging.getLogger("darlun.engine")

_META = torch.device("meta")
_SKIP_PREFIXES = ("visual.", "model.visual.", "lm_head.", "model.lm_head.")


def _load_config(directory: Path) -> dict:
    with open(directory / "config.json") as fh:
        return json.load(fh)


def _construct(cls, config: dict, *, meta: bool, **kwargs) -> nn.Module:
    """Instantiate from a config dict, optionally on the meta device.

    Meta is ONLY for the streaming path: load_state_dict onto meta params is a
    silent no-op, so the resident path must construct with real (CPU) storage.
    """
    factory = cls.from_config_dict if hasattr(cls, "from_config_dict") else None
    if meta:
        with torch.device(_META):
            return factory(config, **kwargs) if factory else cls(**config, **kwargs)
    return factory(config, **kwargs) if factory else cls(**config, **kwargs)


# ---------------------------------------------------------------------------
# transformer
# ---------------------------------------------------------------------------


def load_transformer(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    ram_budget_bytes: int = 0,
    stream: bool = True,
) -> nn.Module:
    directory = Path(directory)
    config = _load_config(directory)

    if not stream:
        model = _construct(QwenImageTransformer, config, meta=False)
        sd = {}
        for st_file in sorted(directory.glob("*.safetensors")):
            sd.update(load_file(str(st_file), device="cpu"))
        model.load_state_dict(sd, strict=True)
        return model.to(device=device, dtype=dtype).eval()

    model = _construct(QwenImageTransformer, config, meta=True)

    seeker = SafetensorsSeeker(directory, ram_budget_bytes=ram_budget_bytes)
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",), device=device, dtype=dtype
    )
    streamer.model.eval()
    # the streamer (and its seeker) stay alive via the forward hooks it
    # registered on the model's blocks
    streamer.model._streamer = streamer  # lets the pipeline offload/onload resident tensors
    return streamer.model


# ---------------------------------------------------------------------------
# text encoder
# ---------------------------------------------------------------------------


def _text_encoder_remap(checkpoint_keys: list[str], model_keys: list[str]) -> dict[str, str]:
    """our_key -> checkpoint_key, with prefix-style detection.

    Handles the transformers Qwen2.5-VL layouts:
      A) "model.language_model.layers...", "model.visual...", "lm_head..."
      B) "model.layers...", "model.embed_tokens...", "visual...", "lm_head..."
      C) already our naming (identity)
    """
    if any(k.startswith("model.language_model.") for k in checkpoint_keys):
        prefix = "model.language_model."
    elif any(k.startswith("model.") for k in checkpoint_keys):
        prefix = "model."
    else:
        prefix = ""

    remap: dict[str, str] = {}
    for k in checkpoint_keys:
        if k.startswith(_SKIP_PREFIXES):
            continue
        if prefix and k.startswith(prefix):
            our_key = k[len(prefix) :]
            remap[our_key] = k
        elif not prefix:
            remap[k] = k

    missing = [k for k in model_keys if k not in remap]
    if missing:
        raise KeyError(
            f"text encoder checkpoint does not cover {len(missing)} model keys "
            f"(first: {missing[:3]}; prefix style={prefix or 'none'})"
        )
    return remap


def load_text_encoder(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    ram_budget_bytes: int = 0,
    stream: bool = True,
) -> nn.Module:
    directory = Path(directory)
    config = _load_config(directory)
    text_config = config.get("text_config", config)

    if not stream:
        model = _construct(Qwen2_5VLTextEncoder, text_config, meta=False)
        sd = {}
        for st_file in sorted(directory.glob("*.safetensors")):
            sd.update(load_file(str(st_file), device="cpu"))
        remap = _text_encoder_remap(list(sd), [k for k, _ in model.named_parameters()])
        sd = {our: sd[ckpt] for our, ckpt in remap.items()}
        model.load_state_dict(sd, strict=True)
        return model.to(device=device, dtype=dtype).eval()

    model = _construct(Qwen2_5VLTextEncoder, text_config, meta=True)

    seeker = SafetensorsSeeker(directory, ram_budget_bytes=ram_budget_bytes)
    remap = _text_encoder_remap(seeker.keys(), [k for k, _ in model.named_parameters()])
    streamer = NaiveBlockStreamer(
        model,
        RemappedSeeker(seeker, remap),
        stream_prefixes=("layers.",),
        device=device,
        dtype=dtype,
    )
    streamer.model.eval()
    streamer.model._streamer = streamer  # lets the pipeline offload/onload resident tensors
    return streamer.model


# ---------------------------------------------------------------------------
# vae (always resident — ~254 MB)
# ---------------------------------------------------------------------------


def load_vae(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    directory = Path(directory)
    config = _load_config(directory)
    model = QwenImageVAE.from_config_dict(config)
    sd = {}
    for st_file in sorted(directory.glob("*.safetensors")):
        sd.update(load_file(str(st_file), device="cpu"))
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype).eval()


# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------


def load_tokenizer(directory: str | Path):
    """HF fast tokenizer (transformers dep kept for tokenizer fidelity — the
    34-token template alignment is tokenizer-specific; T2 verifies it)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(directory))


# ---------------------------------------------------------------------------
# Qwen-Image-2.1 (DESIGN.md §4 — single-stream transformer, Qwen3-VL TE,
# RGBA Wan-family VAE). Same streaming pattern as above; the seeker factory
# picks GGUF (unsloth quants — the product path) or safetensors automatically.
# ---------------------------------------------------------------------------


def _make_seeker(directory: Path, ram_budget_bytes: int, remap: dict[str, str] | None = None, prefer: str = "auto"):
    """Weight seeker for a directory. ``prefer``: ``auto`` (GGUF if present else
    safetensors), ``safetensors`` (force the lossless path even if a quantized
    GGUF sits alongside — the bit-exact default), or ``gguf`` (require one)."""
    gguf_files = sorted(directory.glob("*.gguf"))
    use_gguf = bool(gguf_files) if prefer == "auto" else prefer == "gguf"
    if prefer == "gguf" and not gguf_files:
        raise FileNotFoundError(f"prefer=gguf but no *.gguf files in {directory}")
    if use_gguf:
        from darlun.engine.io.gguf_seeker import GgufSeeker

        seeker = GgufSeeker(gguf_files, ram_budget_bytes=ram_budget_bytes)
    else:
        seeker = SafetensorsSeeker(directory, ram_budget_bytes=ram_budget_bytes)
    if remap is not None:
        seeker = RemappedSeeker(seeker, remap)
    return seeker


def _load_resident(model: nn.Module, seeker) -> nn.Module:
    """Full-resident load through any seeker (big-GPU path / testing)."""
    sd = {k: seeker.get(k) for k, _ in model.named_parameters()}
    model.load_state_dict(sd, strict=True)
    return model


# ---------------------------------------------------------------------------
# GGUF Qwen-Image-2.1 transformer keymap (unsloth layout -> our diffusers names)
# ---------------------------------------------------------------------------

_GGUF_Q21_PREFIX = "model.diffusion_model."


class _GgufTransformer21Seeker:
    """GGUF -> diffusers-identity keymap for the Qwen-Image-2.1 transformer.

    Two GGUF layouts are accepted:

    - **unsloth** (``model.diffusion_model.`` prefix + fused SwiGLU
      ``img_mlp.gate_up.weight``): the prefix is stripped and each fused FFN
      weight is split into our separate ``gate_layer``/``proj`` pair.
    - **bare diffusers names** (e.g. chatrlabs Qwen-Image-2.1 fine-tunes,
      no prefix + already-separate ``gate_layer``/``proj``): an identity map.

    The wrapped :class:`~darlun.engine.io.gguf_seeker.GgufSeeker` already
    returns tensors reshaped to PyTorch layout, so this adapter only translates
    names (and splits fused FFN weights).  Presents the same
    ``keys()/__contains__/get()/get_many()/cache_stats()/close()`` surface, so
    the streaming engine and :func:`_load_resident` consume it unchanged.
    """

    def __init__(self, inner):
        self._inner = inner
        self._remap: dict[str, tuple[str, str]] = {}
        for ckpt_key in inner.keys():
            # strip the unsloth prefix only when it is actually present; the
            # chatrlabs layout ships bare diffusers names and needs no strip
            our = (
                ckpt_key[len(_GGUF_Q21_PREFIX):]
                if ckpt_key.startswith(_GGUF_Q21_PREFIX)
                else ckpt_key
            )
            if our.endswith(".img_mlp.gate_up.weight"):
                base = our[: -len("gate_up.weight")]
                self._remap[base + "gate_layer.weight"] = ("gate", ckpt_key)
                self._remap[base + "proj.weight"] = ("up", ckpt_key)
            else:
                self._remap[our] = ("plain", ckpt_key)

    def keys(self) -> list[str]:
        return list(self._remap)

    def __contains__(self, key: str) -> bool:
        return key in self._remap

    def __len__(self) -> int:
        return len(self._remap)

    def get(self, key: str, device=None, dtype=None) -> torch.Tensor:
        kind, ckpt_key = self._remap[key]
        tensor = self._inner.get(ckpt_key, device=device, dtype=dtype)
        if kind == "gate":
            tensor = tensor.chunk(2, dim=0)[0]
        elif kind == "up":
            tensor = tensor.chunk(2, dim=0)[1]
        return tensor

    def get_many(self, keys, device=None, dtype=None):
        return {k: self.get(k, device=device, dtype=dtype) for k in keys}

    def cache_stats(self):
        return self._inner.cache_stats()

    def warm(self):
        self._inner.warm()

    def clear_cache(self):
        self._inner.clear_cache()

    def close(self):
        self._inner.close()


def _transformer21_seeker(directory: Path, ram_budget_bytes: int, remap: dict[str, str] | None = None):
    """Seeker for the 2.1 transformer: GGUF (auto keymap) or safetensors."""
    gguf_files = sorted(directory.glob("*.gguf"))
    if gguf_files:
        from darlun.engine.io.gguf_seeker import GgufSeeker

        seeker = GgufSeeker(gguf_files, ram_budget_bytes=ram_budget_bytes)
        return _GgufTransformer21Seeker(seeker) if remap is None else RemappedSeeker(seeker, remap)
    seeker = SafetensorsSeeker(directory, ram_budget_bytes=ram_budget_bytes)
    if remap is not None:
        seeker = RemappedSeeker(seeker, remap)
    return seeker


def load_transformer21(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    ram_budget_bytes: int = 0,
    vram_budget_bytes: int = 0,
    stream: bool = True,
    keymap: dict[str, str] | None = None,
    rope_real: bool = False,
) -> nn.Module:
    """QwenImage21Transformer from a diffusers-format or GGUF directory.

    ``keymap``: checkpoint_key -> our_key translation for non-identity
    checkpoints; None = identity (diffusers safetensors) or, for GGUF, the
    built-in unsloth keymap (``model.diffusion_model.`` prefix + fused
    ``img_mlp.gate_up.weight`` split).

    ``rope_real``: Darlun extension — the real-arithmetic rotary form that
    torch.compile can trace (ULP-level vs the complex default).
    """
    from darlun.engine.models.qwen_image21.transformer import QwenImage21Transformer

    directory = Path(directory)
    config = _load_config(directory)
    # keymap direction: our loader convention is our_key -> checkpoint_key
    remap = {our: ck for ck, our in keymap.items()} if keymap else None

    if not stream:
        model = _construct(QwenImage21Transformer, config, meta=False, rope_real=rope_real)
        seeker = _transformer21_seeker(directory, ram_budget_bytes, remap)
        return _load_resident(model, seeker).to(device=device, dtype=dtype).eval()

    model = _construct(QwenImage21Transformer, config, meta=True, rope_real=rope_real)
    seeker = _transformer21_seeker(directory, ram_budget_bytes, remap)
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=("transformer_blocks.",), device=device, dtype=dtype,
        vram_budget_bytes=vram_budget_bytes,
    )
    streamer.model.eval()
    streamer.model._streamer = streamer  # lets the pipeline offload/onload resident tensors
    if ram_budget_bytes > 0:
        if streamer.fully_pinned:
            # every block is VRAM-resident, so the CPU-side RAM cache is
            # redundant. Free it so the text encoder (loaded next) can use the
            # RAM budget instead of faulting 17.5 GB from disk per prompt.
            seeker.clear_cache()
        else:
            # streamed blocks re-read per step: pre-load them into RAM once
            seeker.warm()
    return streamer.model


def load_text_encoder21(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    ram_budget_bytes: int = 0,
    stream: bool = True,
    te_quant: str = "bf16",
    prewarm: bool = True,
    prewarm_headroom_bytes: int = 6 * 2**30,
) -> nn.Module:
    """Qwen3VLTextEncoder from a transformers-format directory (checkpoint keys
    carry the ``model.language_model.`` prefix; visual/lm_head are skipped).

    ``te_quant``: ``bf16`` (default, bit-exact safetensors) or ``q8`` — the
    opt-in Q8_0 GGUF (see ``darlun.tools.quantize_te``), which halves the bytes
    streamed off NVMe with no extra RAM. ``q8`` requires a ``*.gguf`` to exist.

    ``prewarm``: when the box has free RAM (MemAvailable) above the encoder size
    plus ``prewarm_headroom_bytes``, read the weights into the OS page cache at
    load so the *first* prompt encodes from RAM (~3s) instead of paying one cold
    ~8.5s read. Uses reclaimable page-cache pages, not owned RAM, so a co-tenant
    (an LLM on the same box) can always take the memory back — a pre-warm can
    never push the neighbour toward swap. When there is not clearly room, it is
    skipped and weights stream from disk on demand (the cold behaviour).
    """
    from darlun.engine.models.text_encoder.qwen3vl import Qwen3VLTextEncoder

    directory = Path(directory)
    config = _load_config(directory)
    text_config = config.get("text_config", config)
    prefer = "gguf" if te_quant == "q8" else "safetensors"

    if not stream:
        model = _construct(Qwen3VLTextEncoder, text_config, meta=False)
        seeker = _make_seeker(directory, ram_budget_bytes, prefer=prefer)
        remap = _text_encoder_remap(seeker.keys(), [k for k, _ in model.named_parameters()])
        return _load_resident(model, RemappedSeeker(seeker, remap)).to(device=device, dtype=dtype).eval()

    model = _construct(Qwen3VLTextEncoder, text_config, meta=True)
    seeker = _make_seeker(directory, ram_budget_bytes, prefer=prefer)
    remap = _text_encoder_remap(seeker.keys(), [k for k, _ in model.named_parameters()])
    remapped = RemappedSeeker(seeker, remap)
    streamer = NaiveBlockStreamer(
        model,
        remapped,
        stream_prefixes=("layers.",),
        device=device,
        dtype=dtype,
    )
    streamer.model.eval()
    streamer.model._streamer = streamer  # lets the pipeline offload/onload resident tensors
    if prewarm:
        # Read the encoder weights into the (reclaimable) OS page cache so the
        # first prompt encodes from RAM, not a cold ~8.5s NVMe read. Gated on
        # MemAvailable inside prefault(); never forces swap (see load docstring),
        # so it is safe next to a co-tenant LLM. This is the same residency you
        # otherwise only get *after* the first generation.
        remapped.prefault(headroom_bytes=prewarm_headroom_bytes)
    return streamer.model


def load_vae21(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """QwenImage21VAE — always resident (RGBA Wan-family, ~1.4 GB bf16)."""
    from darlun.engine.models.vae.qwen_image21_vae import QwenImage21VAE

    directory = Path(directory)
    config = _load_config(directory)
    model = QwenImage21VAE.from_config_dict(config)
    sd = {}
    for st_file in sorted(directory.glob("*.safetensors")):
        sd.update(load_file(str(st_file), device="cpu"))
    model.load_state_dict(sd, strict=True)
    # Tiling is left disabled: it was a workaround for a decode OOM whose real
    # cause was an autograd leak (fixed), and its 256px/192px linear-blend
    # stitching leaves visible seams. The server caps size at 1024px, which
    # decodes full-res within budget; tiled_decode remains available if a
    # caller re-enables it for large images.
    model = model.to(device=device, dtype=dtype).eval()
    # inference-only: without this the VAE's params (requires_grad=True by
    # default, unlike the streamed transformer/TE) make autograd retain every
    # intermediate activation during decode — a multi-GB leak per tile.
    model.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# FLUX.3 Image Klein (KLEIN-PLAN.md §4).
#
# The FLUX.3 checkpoint (black-forest-labs/flux-3-image-klein) ships BOTH the
# classic diffusers component layout AND a single-file ModularPipeline layout
# (verified against the HF file listing, 2026-12-11):
#
#   transformer/   config.json + diffusion_pytorch_model-*.safetensors(+index)  [classic]
#   vae/           config.json + diffusion_pytorch_model.safetensors            [classic]
#   text_encoder/  config.json + model-*.safetensors(+index)                    [transformers]
#   model.safetensors + manifest.json + config.json                            [single-file modular]
#   variants/{fp8r,nvfp4}/...                                                   [quantized single-file]
#
# We prefer the classic layout (identity keymap, same pattern as the Qwen
# loaders above) and fall back to the single-file modular layout (prefix
# detected from the safetensors keys). The repo is gated (FLUX.3 Kommunity
# License) so download must pass ``token=True`` (KLEIN-PLAN.md §1). NOTE: the
# exact ``manifest.json`` schema is confirmed by M0 once the license gate is
# accepted — the prefix-detection fallback covers both layouts until then.
# ---------------------------------------------------------------------------

_FLUX3_STREAM_PREFIXES = (
    "mode_blocks.image.",
    "mode_blocks.image_cond.",
    "txt_mode_blocks.",
    "single_transformer_blocks.",
)

# diffusers Flux3Transformer2DModel declares `_keep_in_fp32_modules = ["norm_q",
# "norm_k"]`: the QK-norms stay fp32 even when the rest of the model loads in
# bf16 (matching the BFL implementation, which runs QK-norm + RoPE in fp32).
_FLUX3_FP32_KEY_SUFFIXES = (".norm_q.weight", ".norm_k.weight")


def _keep_flux3_fp32_modules(model: nn.Module) -> None:
    """Cast the FLUX.3 QK-norm weights back to fp32 after a bf16 resident load
    (the resident path; the streamer does it via ``fp32_key_suffixes``)."""
    for name, param in model.named_parameters():
        if name.endswith(_FLUX3_FP32_KEY_SUFFIXES):
            param.data = param.data.float()


def _flux3_component_dir(directory: Path, component: str) -> Path:
    """Classic subdirectory when present, else the single-file directory."""
    subdir = directory / component
    return subdir if subdir.is_dir() else directory


def _flux3_component_config(directory: Path, component: str) -> dict:
    """Config dict for one component: the classic ``<component>/config.json``, or
    the single-file manifest.json (component-keyed), falling back to the root
    config.json."""
    subdir = directory / component
    if (subdir / "config.json").exists():
        return _load_config(subdir)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if isinstance(manifest, dict) and component in manifest and isinstance(manifest[component], dict):
            return manifest[component]
    return _load_config(directory)


def _flux3_component_seeker(directory: Path, component: str, ram_budget_bytes: int):
    """SafetensorsSeeker over a component's weights.

    Classic layout: the ``<component>/`` subdirectory (identity keymap via the
    shard index or single-file scan). Single-file modular: the root directory,
    remapped to strip the ``<component>.`` key prefix.
    """
    subdir = directory / component
    if subdir.is_dir():
        return SafetensorsSeeker(subdir, ram_budget_bytes=ram_budget_bytes)
    seeker = SafetensorsSeeker(directory, ram_budget_bytes=ram_budget_bytes)
    keys = seeker.keys()
    prefix = f"{component}."
    if any(k.startswith(prefix) for k in keys):
        remap = {k[len(prefix):]: k for k in keys if k.startswith(prefix)}
    else:
        remap = {k: k for k in keys}
    return RemappedSeeker(seeker, remap)


def load_flux3_transformer(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    ram_budget_bytes: int = 0,
    vram_budget_bytes: int = 0,
    stream: bool = True,
) -> nn.Module:
    """Flux3Transformer from a single-file modular checkpoint directory.

    The seeker reads ``model.safetensors`` and strips the ``transformer.``
    prefix; the streaming prefixes are the per-mode and joint blocks
    (KLEIN-PLAN.md §5). ``context_embedder`` and the modulations stay resident.
    """
    from darlun.engine.models.flux.transformer import Flux3Transformer

    directory = Path(directory)
    config = _flux3_component_config(directory, "transformer")

    if not stream:
        model = _construct(Flux3Transformer, config, meta=False)
        seeker = _flux3_component_seeker(directory, "transformer", ram_budget_bytes)
        model = _load_resident(model, seeker).to(device=device, dtype=dtype).eval()
        _keep_flux3_fp32_modules(model)
        return model

    model = _construct(Flux3Transformer, config, meta=True)
    seeker = _flux3_component_seeker(directory, "transformer", ram_budget_bytes)
    streamer = NaiveBlockStreamer(
        model, seeker, stream_prefixes=_FLUX3_STREAM_PREFIXES, device=device, dtype=dtype,
        vram_budget_bytes=vram_budget_bytes, fp32_key_suffixes=_FLUX3_FP32_KEY_SUFFIXES,
    )
    streamer.model.eval()
    streamer.model._streamer = streamer
    if ram_budget_bytes > 0:
        if streamer.fully_pinned:
            seeker.clear_cache()
        else:
            seeker.warm()
    return streamer.model


def load_flux3_vae(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Flux2VAE — always resident. The FLUX.3 recipe runs the VAE in fp32 (the
    root config's ``vae.dtype`` is ``float32`` and the vae config sets
    ``force_upcast``), so the default dtype is fp32 (~168 MB at the real config);
    the ``bn`` running stats are loaded with the rest of the state."""
    from darlun.engine.models.vae.flux2_vae import Flux2VAE

    directory = Path(directory)
    config = _flux3_component_config(directory, "vae")
    model = Flux2VAE.from_config_dict(config)
    seeker = _flux3_component_seeker(directory, "vae", ram_budget_bytes=0)
    # load parameters AND buffers (the ``bn`` BatchNorm2d running stats are
    # buffers, not parameters, and are part of the checkpoint)
    sd = {k: seeker.get(k) for k in model.state_dict().keys() if k in seeker}
    missing = set(model.state_dict().keys()) - set(sd.keys())
    if missing - {"bn.num_batches_tracked"}:
        raise KeyError(f"FLUX.3 vae checkpoint missing keys: {sorted(missing)}")
    model.load_state_dict(sd, strict=False)  # num_batches_tracked may be absent (inference-only counter)
    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    return model


def load_flux3_text_encoder(
    directory: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    ram_budget_bytes: int = 0,
    stream: bool = True,
) -> "Flux3TextEncoder":
    """Qwen3-VL-4B text tower wrapped for the FLUX.3 multi-depth output.

    The checkpoint's ``text_encoder.`` keys carry the full
    ``Qwen3VLForConditionalGeneration`` layout (``model.language_model.`` prefix
    + ``model.visual.*``/``lm_head.*`` we skip); the bare text-tower keys load
    into :class:`~darlun.engine.models.text_encoder.qwen3vl.Qwen3VLTextEncoder`.
    """
    from darlun.engine.models.text_encoder.qwen3vl import Qwen3VLTextEncoder
    from darlun.engine.models.text_encoder.qwen3vl_flux3 import Flux3TextEncoder

    directory = Path(directory)
    config = _flux3_component_config(directory, "text_encoder")
    text_config = config.get("text_config", config)

    if not stream:
        model = _construct(Qwen3VLTextEncoder, text_config, meta=False)
        seeker = _flux3_component_seeker(directory, "text_encoder", ram_budget_bytes)
        remap = _text_encoder_remap(seeker.keys(), [k for k, _ in model.named_parameters()])
        return Flux3TextEncoder(
            _load_resident(model, RemappedSeeker(seeker, remap)).to(device=device, dtype=dtype).eval(),
            _load_flux3_processor(directory),
        )

    model = _construct(Qwen3VLTextEncoder, text_config, meta=True)
    seeker = _flux3_component_seeker(directory, "text_encoder", ram_budget_bytes)
    remap = _text_encoder_remap(seeker.keys(), [k for k, _ in model.named_parameters()])
    streamer = NaiveBlockStreamer(
        model, RemappedSeeker(seeker, remap), stream_prefixes=("layers.",), device=device, dtype=dtype,
    )
    streamer.model.eval()
    streamer.model._streamer = streamer
    return Flux3TextEncoder(streamer.model, _load_flux3_processor(directory))


def _load_flux3_processor(directory: Path):
    """Load the Qwen3-VL processor for the FLUX.3 chat template + tokenizer.

    Falls back to the text encoder's own config when the checkpoint does not
    bundle a ``processor/`` directory (the Qwen3-VL-4B processor is a separate
    gated repo referenced by the manifest in the real checkpoint).
    """
    from transformers import AutoProcessor

    processor_dir = directory / "processor"
    if processor_dir.exists():
        return AutoProcessor.from_pretrained(str(processor_dir))
    # M0 note: the real checkpoint references the Qwen3-VL-4B processor repo
    # (e.g. Qwen/Qwen3-VL-4B-Instruct); the caller should supply it explicitly
    # until the manifest-driven download wires it in (KLEIN-PLAN.md §8).
    raise FileNotFoundError(
        f"no processor/ in {directory}; supply the Qwen3-VL-4B processor explicitly "
        "(the FLUX.3 checkpoint references it via manifest.json, resolved in M0)"
    )