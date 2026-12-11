"""T2: real-weight header checks — no GPU, minimal RAM (DESIGN.md §4.5).

Runs against the downloaded Qwen/Qwen-Image directory (``DARLUN_MODEL_DIR``,
default ``/opt/darlun/models/Qwen-Image``). Skipped when weights are absent,
so the suite stays green on dev boxes.

Checks (headers only — no tensor data is loaded):
1. transformer: every model parameter exists in the checkpoint shards with a
   matching shape (dtype reported; bf16 expected)
2. text_encoder: keymap covers every model parameter (transformers
   ``model.language_model.*`` layout, visual/lm_head skipped)
3. vae: full strict coverage
4. tokenizer: the recipe's drop_idx contract — the template's prefix (before
   ``{}``) tokenizes to exactly 34 tokens and neither boundary merges, so
   drop_idx=34 keeps exactly [prompt tokens][suffix]
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from safetensors import safe_open  # noqa: E402

MODEL_DIR = Path(os.environ.get("DARLUN_MODEL_DIR", "/opt/darlun/models/Qwen-Image"))


@pytest.fixture(scope="module")
def model_dir() -> Path:
    if not (MODEL_DIR / "transformer" / "config.json").exists():
        pytest.skip(f"no real weights at {MODEL_DIR} (set DARLUN_MODEL_DIR)")
    return MODEL_DIR


def _header_index(directory: Path) -> dict[str, Path]:
    """key -> shard path, via index json when present else header scan."""
    index_files = sorted(directory.glob("*index.json"))
    if index_files:
        weight_map = json.loads(index_files[0].read_text())["weight_map"]
        return {k: directory / shard for k, shard in weight_map.items()}
    keymap: dict[str, Path] = {}
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                keymap[k] = path
    return keymap


def _header_shapes(keys_and_paths: dict[str, Path]) -> dict[str, tuple]:
    """key -> (shape, dtype string) without loading data."""
    out: dict[str, tuple] = {}
    by_path: dict[Path, list[str]] = {}
    for k, p in keys_and_paths.items():
        by_path.setdefault(p, []).append(k)
    for path, keys in by_path.items():
        with safe_open(path, framework="pt") as f:
            for k in keys:
                sl = f.get_slice(k)
                out[k] = (tuple(sl.get_shape()), sl.get_dtype())
    return out


@pytest.mark.t2
def test_transformer_full_coverage(model_dir):
    from darlun.engine.models.qwen_image.transformer import QwenImageTransformer

    tf_dir = model_dir / "transformer"
    config = json.loads((tf_dir / "config.json").read_text())
    with torch.device("meta"):
        model = QwenImageTransformer.from_config_dict(config)

    keymap = _header_index(tf_dir)
    model_keys = [k for k, _ in model.named_parameters()]
    missing = [k for k in model_keys if k not in keymap]
    assert not missing, f"transformer checkpoint missing {len(missing)} keys (first: {missing[:3]})"

    headers = _header_shapes({k: keymap[k] for k in model_keys})
    bad = []
    for k in model_keys:
        shape, dtype = headers[k]
        param = dict(model.named_parameters())[k]
        if tuple(param.shape) != shape:
            bad.append(f"{k}: model {tuple(param.shape)} vs ckpt {shape}")
    assert not bad, f"shape mismatches: {bad[:5]}"

    dtypes = {headers[k][1] for k in model_keys}
    print(f"\ntransformer: {len(model_keys)} params covered, ckpt dtypes={dtypes}")
    assert "BF16" in dtypes or "F16" in dtypes or "F32" in dtypes


@pytest.mark.t2
def test_text_encoder_keymap_coverage(model_dir):
    from darlun.engine.loader import _text_encoder_remap
    from darlun.engine.models.text_encoder.qwen25_vl import Qwen2_5VLTextEncoder

    te_dir = model_dir / "text_encoder"
    config = json.loads((te_dir / "config.json").read_text())
    text_config = config.get("text_config", config)
    with torch.device("meta"):
        model = Qwen2_5VLTextEncoder.from_config_dict(text_config)

    keymap = _header_index(te_dir)
    ckpt_keys = list(keymap)
    model_keys = [k for k, _ in model.named_parameters()]
    remap = _text_encoder_remap(ckpt_keys, model_keys)  # raises on coverage gaps

    headers = _header_shapes({ckpt: keymap[ckpt] for ckpt in remap.values()})
    bad = []
    for our_key, ckpt_key in remap.items():
        shape, _dtype = headers[ckpt_key]
        param = dict(model.named_parameters())[our_key]
        if tuple(param.shape) != shape:
            bad.append(f"{our_key}: model {tuple(param.shape)} vs ckpt {shape}")
    assert not bad, f"shape mismatches: {bad[:5]}"

    skipped = [k for k in ckpt_keys if k not in remap.values()]
    print(f"\ntext_encoder: {len(remap)} params mapped, {len(skipped)} checkpoint keys skipped")
    assert all(k.startswith(("visual.", "model.visual.", "lm_head.", "model.lm_head.")) for k in skipped)


@pytest.mark.t2
def test_vae_full_coverage(model_dir):
    from darlun.engine.models.vae.qwen_image_vae import QwenImageVAE

    vae_dir = model_dir / "vae"
    config = json.loads((vae_dir / "config.json").read_text())
    model = QwenImageVAE.from_config_dict(config)

    keymap = _header_index(vae_dir)
    model_keys = [k for k, _ in model.named_parameters()]
    missing = [k for k in model_keys if k not in keymap]
    assert not missing, f"vae checkpoint missing {len(missing)} keys (first: {missing[:3]})"

    headers = _header_shapes({k: keymap[k] for k in model_keys})
    bad = [
        k for k in model_keys
        if tuple(dict(model.named_parameters())[k].shape) != headers[k][0]
    ]
    assert not bad, f"vae shape mismatches: {bad[:5]}"
    print(f"\nvae: {len(model_keys)} params covered")


@pytest.mark.t2
def test_tokenizer_34_token_alignment(model_dir):
    """The recipe's TEMPLATE_START_IDX=34 contract against the real tokenizer.

    The contract: the template's PREFIX (everything before ``{}``) tokenizes to
    exactly 34 tokens, so drop_idx=34 removes precisely the system+user
    scaffolding and keeps ``[prompt tokens][suffix]``. Note the full template
    with an empty ``{}`` is 39 tokens (34 prefix + 5 suffix) — the suffix after
    the prompt is NOT part of the drop region; measuring the empty template is
    the wrong check.
    """
    from transformers import AutoTokenizer

    from darlun.engine.models.text_encoder.prompting import (
        PROMPT_TEMPLATE_ENCODE,
        TEMPLATE_START_IDX,
    )

    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
    prefix, suffix = PROMPT_TEMPLATE_ENCODE.split("{}")

    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    suffix_ids = tok(suffix, add_special_tokens=False)["input_ids"]
    assert len(prefix_ids) == TEMPLATE_START_IDX, (
        f"template prefix tokenizes to {len(prefix_ids)} tokens, recipe expects "
        f"{TEMPLATE_START_IDX} — drop_idx would eat prompt tokens or leave "
        f"scaffolding behind"
    )

    prompt_text = "a tiny cat"
    full = tok(PROMPT_TEMPLATE_ENCODE.format(prompt_text), add_special_tokens=False)["input_ids"]
    # boundary checks: prefix and suffix tokenize identically in full context
    # (no BPE merge across either boundary)
    assert full[:TEMPLATE_START_IDX] == prefix_ids, "prefix boundary merges tokens"
    assert full[len(full) - len(suffix_ids):] == suffix_ids, "suffix boundary merges tokens"

    prompt_tokens = full[TEMPLATE_START_IDX:len(full) - len(suffix_ids)]
    assert len(prompt_tokens) > 0, "prompt contributed no tokens"
    assert tok.decode(prompt_tokens) == prompt_text, (
        f"prompt tokens decode to {tok.decode(prompt_tokens)!r}, expected {prompt_text!r}"
    )
    print(
        f"\ntokenizer: prefix={len(prefix_ids)} (recipe {TEMPLATE_START_IDX}), "
        f"suffix={len(suffix_ids)}, prompt adds {len(prompt_tokens)} tokens"
    )
