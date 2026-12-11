"""GGUF writer + Q8_0 quantizer — the encode half of the io layer (DESIGN.md §5.1).

``gguf.py`` reads and dequantizes GGUF; this writes it. It exists for one job:
produce a quantized *text encoder* GGUF that keeps the *safetensors checkpoint
key names*, so ``_make_seeker`` picks it up and the existing ``GgufSeeker`` +
``_text_encoder_remap`` + ``NaiveBlockStreamer`` path works unchanged. The
encoder's cost is streaming 17.5 GB bf16 off NVMe; Q8_0 halves that to ~8.75 GB
with no extra RAM — the only encode lever on a RAM-starved, co-tenant box.

Q8_0 is bit-compatible with the reader's :func:`gguf.dequantize_q8_0`: a
32-weight block is ``fp16 d`` + 32 int8, ``w = d*q``. We compute the fp16 scale
first and use that same rounded value to produce the int8 codes, so a
quantize→dequant round-trip is self-consistent (the reader only ever sees the
stored fp16 scale).

Two write paths share one plan: :func:`write_gguf` (eager, for tests and small
models) and :func:`write_gguf_lazy` (streaming, for the 17.5 GB text encoder —
it materializes one tensor at a time so the conversion never spikes RAM on a
box already nearly full by a co-tenant).

This is a LOSSY, opt-in path — the bit-exact default stays bf16 safetensors.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Callable, Iterable

import torch

from .gguf import DEFAULT_ALIGNMENT, F32, F16, GGUF_MAGIC, Q8_0

_KV_UINT32 = 4
_KV_STRING = 8
_BF16 = 30

# Float weights that must stay lossless even in the quantized TE: the input
# embedding table and final norm are quality-sensitive and cheap to keep exact
# (embed_tokens is ~1.2 GB of the 17.5 GB), and quantizing along the vocab axis
# mixes scales across rows. Everything else 2-D+ goes to Q8_0.
_LOSSLESS_SUBSTRINGS = ("embed_tokens", "lm_head")


def quantize_q8_0(w: torch.Tensor, *, chunk_blocks: int = 1 << 20) -> torch.Tensor:
    """Quantize a float tensor to flat Q8_0 packed bytes (uint8).

    Blocks of 32 weights (last block zero-padded; the reader reads ``numel`` and
    drops the pad), matching the reader's block layout byte-for-byte. Processed
    in ``chunk_blocks``-block slices so peak memory is bounded — a 17.5 GB TE has
    tensors whose fp32 copy alone would pressure a co-tenant's box otherwise.
    """
    x = w.detach().to(torch.float32).reshape(-1)
    numel = x.numel()
    n_blocks = -(-numel // 32)
    out = torch.empty(n_blocks * 34, dtype=torch.uint8)
    start = 0
    while start < numel:
        end = min(start + chunk_blocks * 32, numel)
        blocks = x[start:end]
        pad = (-blocks.numel()) % 32
        if pad:
            blocks = torch.cat([blocks, blocks.new_zeros(pad)])
        blocks = blocks.reshape(-1, 32)

        amax = blocks.abs().amax(dim=1)
        d = (amax / 127.0).to(torch.float16).to(torch.float32)  # the stored scale
        safe = torch.where(d > 0, d, torch.ones_like(d))
        q = torch.clamp(torch.round(blocks / safe.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
        q = torch.where((amax == 0).unsqueeze(1), torch.zeros_like(q), q)

        d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)  # LE fp16 → 2 bytes
        block = torch.cat([d_bytes, q.view(torch.uint8)], dim=1)  # (nb, 34)
        n = block.numel()
        out[start // 32 * 34: start // 32 * 34 + n] = block.reshape(-1)
        start = end
    return out


def _q8_packed_numel(numel: int) -> int:
    return -(-numel // 32) * 34


def _itemsize(dtype: torch.dtype) -> int:
    return {torch.bfloat16: 2, torch.float32: 4, torch.float16: 2}[dtype]


def ggml_type_for(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> int:
    """Q8_0 for 2-D+ float weights (except the lossless list); else native."""
    if torch.is_floating_point(torch.empty(0, dtype=dtype)) and len(shape) >= 2 and not any(
        s in name for s in _LOSSLESS_SUBSTRINGS
    ):
        return Q8_0
    return {torch.bfloat16: _BF16, torch.float32: F32, torch.float16: F16}.get(dtype, _BF16)


def packed_numel(type_id: int, shape: tuple[int, ...]) -> int:
    numel = 1
    for d in shape:
        numel *= d
    if type_id == Q8_0:
        return _q8_packed_numel(numel)
    return numel * {Q8_0: 0, _BF16: 2, F32: 4, F16: 2}[type_id]


def _pack_tensor(name: str, t: torch.Tensor) -> tuple[int, torch.Tensor]:
    ttype = ggml_type_for(name, tuple(t.shape), t.dtype)
    if ttype == Q8_0:
        return ttype, quantize_q8_0(t)
    return ttype, t.contiguous().view(torch.uint8).reshape(-1)


def _write_string(fh, s: str) -> None:
    raw = s.encode("utf-8")
    fh.write(struct.pack("<Q", len(raw)))
    fh.write(raw)


def _write_header(fh, metadata: dict, infos: list[tuple[str, int, tuple[int, ...], int]]) -> int:
    """Write magic/KV/tensor-info table; return the aligned data-section start."""
    fh.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(infos), len(metadata)))
    for key, value in metadata.items():
        _write_string(fh, key)
        if isinstance(value, bool):
            fh.write(struct.pack("<I", 7) + struct.pack("<?", value))
        elif isinstance(value, int):
            fh.write(struct.pack("<I", _KV_UINT32) + struct.pack("<I", value))
        elif isinstance(value, str):
            fh.write(struct.pack("<I", _KV_STRING))
            _write_string(fh, value)
        else:
            raise NotImplementedError(f"GGUF metadata value type {type(value)} for {key!r}")
    for name, ttype, dims, offset in infos:
        _write_string(fh, name)
        fh.write(struct.pack("<I", len(dims)))
        for d in dims:
            fh.write(struct.pack("<Q", d))
        fh.write(struct.pack("<IQ", ttype, offset))
    pos = fh.tell()
    return (pos + DEFAULT_ALIGNMENT - 1) // DEFAULT_ALIGNMENT * DEFAULT_ALIGNMENT


def _plan(specs: Iterable[tuple[str, int, tuple[int, ...], int]]) -> list[tuple[str, int, tuple[int, ...], int]]:
    """(name, type, dims, packed_numel) -> (…, offset) with 32-byte-aligned data."""
    infos, cursor = [], 0
    for name, ttype, dims, pnumel in specs:
        cursor = (cursor + DEFAULT_ALIGNMENT - 1) // DEFAULT_ALIGNMENT * DEFAULT_ALIGNMENT
        infos.append((name, ttype, dims, cursor))
        cursor += pnumel
    return infos


def write_gguf_lazy(
    path: str | Path,
    specs: Iterable[tuple[str, int, tuple[int, ...], int]],
    get_packed: Callable[[str], torch.Tensor],
    metadata: dict | None = None,
) -> None:
    """Stream a GGUF from precomputed ``specs`` + a per-name ``get_packed``.

    ``get_packed(name)`` returns the packed uint8 bytes for that tensor; each is
    written then dropped, so peak RAM is one tensor — the point of this path.
    """
    path = Path(path)
    metadata = dict(metadata or {})
    metadata.setdefault("general.alignment", DEFAULT_ALIGNMENT)
    infos = _plan(specs)
    with open(path, "wb") as fh:
        data_start = _write_header(fh, metadata, infos)
        fh.seek(data_start)
        base = data_start
        for (name, _t, _dims, offset), (_s, _t2, _dims2, pnumel) in zip(infos, specs):
            packed = get_packed(name)
            if packed.numel() != pnumel:
                raise ValueError(f"{name}: get_packed returned {packed.numel()} bytes, spec said {pnumel}")
            fh.seek(base + offset)
            fh.write(packed.numpy().tobytes())
            del packed


def write_gguf(path: str | Path, tensors: list[tuple[str, torch.Tensor]], metadata: dict | None = None) -> None:
    """Eager GGUF v3 writer (tests / small models). Keys are verbatim.

    2-D+ float weights → Q8_0 (except the lossless list); norms/biases and other
    dtypes pass through lossless.
    """
    packed_map = {}
    specs = []
    for name, t in tensors:
        ttype, packed = _pack_tensor(name, t)
        packed_map[name] = packed
        specs.append((name, ttype, tuple(reversed(t.shape)), packed.numel()))
    write_gguf_lazy(path, specs, lambda name: packed_map[name], metadata)
