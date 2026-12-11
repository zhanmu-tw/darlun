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

This is a LOSSY, opt-in path — the bit-exact default stays bf16 safetensors.
"""

from __future__ import annotations

import struct
from pathlib import Path

import torch

from .gguf import DEFAULT_ALIGNMENT, F32, F16, GGUF_MAGIC, Q8_0

_KV_UINT32 = 4
_KV_STRING = 8


def quantize_q8_0(w: torch.Tensor) -> torch.Tensor:
    """Quantize a float tensor to flat Q8_0 packed bytes (uint8).

    Blocks of 32 weights (last block zero-padded; the reader reads ``numel``
    and drops the pad). Matches the reader's block layout byte-for-byte.
    """
    x = w.detach().to(torch.float32).reshape(-1)
    numel = x.numel()
    pad = (-numel) % 32
    if pad:
        x = torch.cat([x, x.new_zeros(pad)])
    blocks = x.reshape(-1, 32)

    amax = blocks.abs().amax(dim=1)
    d = (amax / 127.0).to(torch.float16).to(torch.float32)  # the stored scale
    safe = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.clamp(torch.round(blocks / safe.unsqueeze(1)), -127.0, 127.0).to(torch.int8)
    q = torch.where((amax == 0).unsqueeze(1), torch.zeros_like(q), q)

    d_bytes = d.to(torch.float16).view(torch.uint8).reshape(-1, 2)  # LE fp16 → 2 bytes
    block = torch.cat([d_bytes, q.view(torch.uint8)], dim=1)  # (nb, 34)
    return block.reshape(-1).contiguous()


def _write_string(fh, s: str) -> None:
    raw = s.encode("utf-8")
    fh.write(struct.pack("<Q", len(raw)))
    fh.write(raw)


def _tensor_packed(name: str, t: torch.Tensor) -> tuple[int, tuple[int, ...], torch.Tensor]:
    """(ggml type, ggml dims, packed uint8 bytes) for one tensor.

    2-D+ float weights → Q8_0; everything else (norms, biases, 1-D, int) →
    passthrough in its native dtype (kept lossless — these are tiny).
    """
    shape = tuple(t.shape)
    ggml_dims = tuple(reversed(shape))  # ggml ne[] is fastest-varying first
    if t.is_floating_point() and t.dim() >= 2:
        return Q8_0, ggml_dims, quantize_q8_0(t)
    if t.dtype == torch.bfloat16:
        return 30, ggml_dims, t.view(torch.uint8).reshape(-1).contiguous()  # BF16
    if t.dtype == torch.float32:
        return F32, ggml_dims, t.view(torch.uint8).reshape(-1).contiguous()
    if t.dtype == torch.float16:
        return F16, ggml_dims, t.view(torch.uint8).reshape(-1).contiguous()
    raise NotImplementedError(f"cannot write GGUF for tensor {name!r} dtype {t.dtype}")


def write_gguf(path: str | Path, tensors: list[tuple[str, torch.Tensor]], metadata: dict | None = None) -> None:
    """Write GGUF v3. ``tensors``: list of (name, tensor). Keys are verbatim.

    ``general.alignment`` defaults to 32. Every tensor is 32-byte-aligned in the
    data section, as the reader requires.
    """
    path = Path(path)
    metadata = dict(metadata or {})
    metadata.setdefault("general.alignment", DEFAULT_ALIGNMENT)

    infos = [(name, *_tensor_packed(name, t)) for name, t in tensors]

    # First pass: compute data offsets (each aligned) to fill the info table.
    offsets: list[int] = []
    cursor = 0
    for _name, _type, _dims, packed in infos:
        cursor = (cursor + DEFAULT_ALIGNMENT - 1) // DEFAULT_ALIGNMENT * DEFAULT_ALIGNMENT
        offsets.append(cursor)
        cursor += packed.numel()

    fh = open(path, "wb")
    try:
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
        for (name, ttype, dims, _packed), offset in zip(infos, offsets):
            _write_string(fh, name)
            fh.write(struct.pack("<I", len(dims)))
            for d in dims:
                fh.write(struct.pack("<Q", d))
            fh.write(struct.pack("<IQ", ttype, offset))

        # pad to the aligned data section, then each tensor at its offset
        buf_start = fh.tell()
        data_start = (buf_start + DEFAULT_ALIGNMENT - 1) // DEFAULT_ALIGNMENT * DEFAULT_ALIGNMENT
        fh.write(b"\x00" * (data_start - buf_start))
        base = fh.tell()
        for (_name, _t, _dims, packed), offset in zip(infos, offsets):
            fh.seek(base + offset)
            fh.write(packed.numpy().tobytes())
    finally:
        fh.close()
