"""Quantize a Qwen-Image-2.1 text encoder to a Q8_0 GGUF (opt-in encode speedup).

Why: the encoder's cost is streaming ~16 GB of bf16 layer weights off NVMe on
every generation. On a RAM-starved co-tenant box (a strata engine holds most of
RAM) the encoder can't stay resident, so that stream is the ~8.5s encode floor.
Q8_0 halves the streamed bytes with *no extra RAM*, so encode roughly halves too
— the only lever that never touches the co-tenant.

The output GGUF keeps the safetensors checkpoint key names verbatim, so
``_make_seeker`` picks it up over the ``*.safetensors`` file and the existing
``GgufSeeker`` + ``_text_encoder_remap`` + ``NaiveBlockStreamer`` path runs
unchanged. ``lm_head``/``visual`` are dropped (the text encoder never loads
them); ``embed_tokens`` stays lossless bf16 (quality-sensitive, cheap).

LOSSY and opt-in: point ``--model-dir``'s text_encoder at the GGUF (or run with
the generated file replacing the safetensors) to use it. The bf16 default path
is untouched and remains bit-exact.

Usage:
    python -m darlun.tools.quantize_te <te_dir> [-o out.gguf] [--include-lm-head]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from darlun.engine.io.gguf_writer import ggml_type_for, packed_numel, write_gguf_lazy
from darlun.engine.loader import _SKIP_PREFIXES

_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def _plan(te_file: Path, include_lm_head: bool = False):
    """(specs, bf16_bytes, q8_bytes) from the safetensors *header* only."""
    specs, bf16_bytes, q8_bytes = [], 0, 0
    with safe_open(te_file, framework="pt") as f:
        for name in f.keys():
            if not include_lm_head and name.startswith(_SKIP_PREFIXES):
                continue
            sl = f.get_slice(name)
            shape = tuple(sl.get_shape())
            dtype = _DT[sl.get_dtype()]
            numel = 1
            for d in shape:
                numel *= d
            itemsize = torch.empty(0, dtype=dtype).element_size()
            ttype = ggml_type_for(name, shape, dtype)
            pn = packed_numel(ttype, shape)
            specs.append((name, ttype, tuple(reversed(shape)), pn))
            bf16_bytes += numel * itemsize
            q8_bytes += pn
    return specs, bf16_bytes, q8_bytes


def quantize_te(te_dir: str | Path, out: str | Path | None = None, include_lm_head: bool = False) -> Path:
    te_dir = Path(te_dir)
    st = sorted(te_dir.glob("*.safetensors"))
    if len(st) != 1:
        raise SystemExit(f"expected one safetensors shard in {te_dir}, found {len(st)}")
    out = Path(out) if out else te_dir / "model-q8.gguf"

    specs, bf16_bytes, q8_bytes = _plan(st[0], include_lm_head)
    print(f"{len(specs)} tensors: {bf16_bytes/1e9:.2f} GB bf16 -> {q8_bytes/1e9:.2f} GB Q8_0 "
          f"({100*q8_bytes/bf16_bytes:.0f}% of original)")

    handle = safe_open(st[0], framework="pt")  # one lazy handle; one tensor live at a time

    def get_packed(name: str) -> torch.Tensor:
        t = handle.get_tensor(name)
        from darlun.engine.io.gguf_writer import _pack_tensor

        _ttype, packed = _pack_tensor(name, t)
        del t
        return packed

    write_gguf_lazy(out, specs, get_packed, metadata={"general.architecture": "qwen3vl_te"})
    handle.__exit__(None, None, None)
    print(f"wrote {out} ({out.stat().st_size/1e9:.2f} GB)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize a Qwen-Image-2.1 text encoder to Q8_0 GGUF")
    ap.add_argument("te_dir", help="text_encoder directory (the one with model.safetensors)")
    ap.add_argument("-o", "--out", default=None, help="output .gguf path (default: <te_dir>/model-q8.gguf)")
    ap.add_argument("--include-lm-head", action="store_true", help="keep lm_head/visual (the TE never loads them)")
    args = ap.parse_args()
    quantize_te(args.te_dir, args.out, args.include_lm_head)


if __name__ == "__main__":
    main()
