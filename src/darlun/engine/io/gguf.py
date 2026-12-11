"""GGUF container reader + our own dequantization math (Darlun io layer).

Third-party GGUF support is format-reading only; every dequantization below is
our own torch implementation of the llama.cpp block formats.  Numerics are
validated bit-exact against the numpy reference in the ``gguf`` package
(which mirrors ``ggml-quants.c``) and against real F16 checkpoints.

Supported GGML types
--------------------
- ``Q4_K`` (id 12): 144-byte superblock, 256 weights — fp16 ``d``/``dmin``
  multipliers, 8 sub-blocks of 32 weights with 6-bit scales/mins packed into
  a 12-byte array, 128 bytes of 4-bit values.
  ``w = d*sc_j*q - dmin*mn_j`` with ``q`` in 0..15.
- ``Q5_K`` (id 13): 176-byte superblock, 256 weights — Q4_K plus a 32-byte
  high-bit plane; ``q`` in 0..31, same scale unpacking.
- ``Q6_K`` (id 14): 210-byte superblock, 256 weights — 128 B low-nibble array
  + 64 B two-bit-high array + 16 int8 scales + fp16 ``d``.
  ``w = d*scale_i*(q - 32)`` with ``q`` in 0..63.
- ``Q8_0`` (id 8): 32-weight blocks — fp16 ``d`` + 32 int8 values, ``w = d*q``.
- F32/F16/BF16/F64/I8/I16/I32/I64: zero-copy passthrough views.

Layout notes (llama.cpp ``ggml-quants.c``, cross-checked against the numpy
oracle in ``gguf.quants`` — do not "simplify" the packing orders):

Q4_K ``qs`` nibbles: group ``g`` (0..3) consumes qs bytes ``32g..32g+31``;
weight ``64g+l`` takes the LOW nibble of ``qs[32g+l]``, weight ``64g+32+l``
the HIGH nibble (they belong to sub-blocks ``2g`` and ``2g+1``).  This
interleaving is NOT the naive "byte k = weights 2k, 2k+1" order.

Q4_K scales/mins (``get_scale_min_k4``), sub-block ``j`` over the 12-byte
array ``s``::

    j < 4:  sc6 = s[j] & 0x3F            mn6 = s[j+4] & 0x3F
    j >= 4: sc6 = (s[j+4] & 0x0F) | ((s[j-4] >> 6) << 4)
            mn6 = (s[j+4] >>  4) | ((s[j]   >> 6) << 4)

Q6_K: two 128-weight halves; in half ``h`` (0..1), for ``l`` in 0..31, with
``ql_h = ql+64h``, ``qh_h = qh+32h``, ``sc_h = scales+8h``::

    w = 128h+l     : q = (ql_h[l]    & 0xF) | ((qh_h[l] >> 0) & 3) << 4, scale sc_h[l//16]
    w = 128h+l+32  : q = (ql_h[l+32] & 0xF) | ((qh_h[l] >> 2) & 3) << 4, scale sc_h[l//16+2]
    w = 128h+l+64  : q = (ql_h[l]    >> 4) | ((qh_h[l] >> 4) & 3) << 4, scale sc_h[l//16+4]
    w = 128h+l+96  : q = (ql_h[l+32] >> 4) | ((qh_h[l] >> 6) & 3) << 4, scale sc_h[l//16+6]

All dequant functions are pure torch ops on uint8 packed bytes: device-
agnostic (CPU and CUDA), no numpy round-trips, cached packed data never
mutated (results are fresh tensors).
"""

from __future__ import annotations

import logging
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("darlun.engine")

# -- GGUF container constants -------------------------------------------------

GGUF_MAGIC = 0x46554747  # b"GGUF" read as a little-endian u32
GGUF_VERSIONS = (1, 2, 3)
DEFAULT_ALIGNMENT = 32

# GGUF KV value types we can skip/decode (GGUFValueType enum)
_KV_STRING = 8
_KV_ARRAY = 9
_KV_FORMATS = {
    0: "<B",  # uint8
    1: "<b",  # int8
    2: "<H",  # uint16
    3: "<h",  # int16
    4: "<I",  # uint32
    5: "<i",  # int32
    6: "<f",  # float32
    7: "<?",  # bool
    10: "<Q",  # uint64
    11: "<q",  # int64
    12: "<d",  # float64
}

# -- GGML tensor types ---------------------------------------------------------

F32 = 0
F16 = 1
Q8_0 = 8
Q4_K = 12
Q5_K = 13
Q6_K = 14
BF16 = 30

_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 30: "BF16",
}


def type_name(type_id: int) -> str:
    return _TYPE_NAMES.get(type_id, f"type{type_id}")


# Quantized block geometry: type id -> (name, block bytes, weights per block)
_BLOCK_SPECS = {
    Q4_K: ("Q4_K", 144, 256),
    Q5_K: ("Q5_K", 176, 256),
    Q6_K: ("Q6_K", 210, 256),
    Q8_0: ("Q8_0", 34, 32),
}

# Passthrough types: type id -> torch dtype (zero-copy view of the raw bytes)
_PASSTHROUGH = {
    F32: torch.float32,
    F16: torch.float16,
    BF16: torch.bfloat16,
    28: torch.float64,
    24: torch.int8,
    25: torch.int16,
    26: torch.int32,
    27: torch.int64,
}

_EMPTY_CACHE: dict[torch.dtype, int] = {}


def _itemsize(dtype: torch.dtype) -> int:
    if dtype not in _EMPTY_CACHE:
        _EMPTY_CACHE[dtype] = torch.empty(0, dtype=dtype).element_size()
    return _EMPTY_CACHE[dtype]


def packed_size(type_id: int, numel: int) -> int:
    """Byte size of the packed representation of ``numel`` weights."""
    spec = _BLOCK_SPECS.get(type_id)
    if spec is not None:
        return -(-numel // spec[2]) * spec[1]  # ceil: last block may pad
    dt = _PASSTHROUGH.get(type_id)
    if dt is not None:
        return numel * _itemsize(dt)
    raise NotImplementedError(f"GGML type {type_id} ({type_name(type_id)}) has no size rule")


def is_supported(type_id: int) -> bool:
    return type_id in _BLOCK_SPECS or type_id in _PASSTHROUGH


# -- dequantization (our math; device-agnostic torch) ---------------------------

def _unpack_qk_scales(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """6-bit scales/mins for the 8 sub-blocks from a 12-byte array.

    ``get_scale_min_k4`` layout (llama.cpp): for sub-block j over ``s``:
    ``j < 4``: sc = s[j] & 0x3F, mn = s[j+4] & 0x3F;
    ``j >= 4``: sc = (s[j+4] & 0x0F) | ((s[j-4] >> 6) << 4),
    mn = (s[j+4] >> 4) | ((s[j] >> 6) << 4).  Note ``(x >> 2) & 0x30``
    below is bit-identical to ``(x >> 6) << 4``.
    """
    s_a, s_b, s_h = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    sc = torch.cat([s_a & 0x3F, (s_h & 0x0F) | ((s_a >> 2) & 0x30)], dim=-1)
    mn = torch.cat([s_b & 0x3F, (s_h >> 4) | ((s_b >> 2) & 0x30)], dim=-1)
    return sc, mn


def dequantize_q4_k(packed: torch.Tensor) -> torch.Tensor:
    """Q4_K superblocks -> float32.  ``packed``: (n, 144) uint8 -> (n, 256)."""
    if packed.shape[-1] != 144:
        raise ValueError(f"Q4_K block must be 144 bytes, got {tuple(packed.shape)}")
    n = packed.shape[0]

    d = packed[:, 0:2].view(torch.float16).to(torch.float32)[:, 0]
    dmin = packed[:, 2:4].view(torch.float16).to(torch.float32)[:, 0]
    sc, mn = _unpack_qk_scales(packed[:, 4:16])

    # nibbles: group g -> weights 64g..64g+63 (low nibbles then high nibbles)
    qb = packed[:, 16:144].reshape(n, 4, 32)
    q = torch.stack([qb & 0x0F, qb >> 4], dim=1).transpose(1, 2).reshape(n, 256).to(torch.float32)

    dsc = (d.unsqueeze(-1) * sc.to(torch.float32)).unsqueeze(-1)  # (n, 8, 1)
    dmn = (dmin.unsqueeze(-1) * mn.to(torch.float32)).unsqueeze(-1)
    return (dsc * q.reshape(n, 8, 32) - dmn).reshape(n, 256)


def dequantize_q5_k(packed: torch.Tensor) -> torch.Tensor:
    """Q5_K superblocks -> float32.  ``packed``: (n, 176) uint8 -> (n, 256).

    Layout ``[fp16 d][fp16 dmin][12 B scales][32 B qh][128 B qs]``; same
    nibble interleaving as Q4_K.  The 5th bit of weight ``64g+l`` (resp.
    ``64g+32+l``) is bit ``2g`` (resp. ``2g+1``) of ``qh[l]``.
    """
    if packed.shape[-1] != 176:
        raise ValueError(f"Q5_K block must be 176 bytes, got {tuple(packed.shape)}")
    n = packed.shape[0]

    d = packed[:, 0:2].view(torch.float16).to(torch.float32)[:, 0]
    dmin = packed[:, 2:4].view(torch.float16).to(torch.float32)[:, 0]
    sc, mn = _unpack_qk_scales(packed[:, 4:16])

    qh = packed[:, 16:48]
    qs = packed[:, 48:176].reshape(n, 4, 32)
    shift = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=packed.device).view(1, 4, 1)
    h_lo = (qh.unsqueeze(1) >> shift) & 0x01        # bit 2g   -> weight 64g+l
    h_hi = (qh.unsqueeze(1) >> (shift + 1)) & 0x01  # bit 2g+1 -> weight 64g+32+l
    q = torch.stack([(qs & 0x0F) + 16 * h_lo, (qs >> 4) + 16 * h_hi], dim=1)
    q = q.transpose(1, 2).reshape(n, 256).to(torch.float32)

    dsc = (d.unsqueeze(-1) * sc.to(torch.float32)).unsqueeze(-1)
    dmn = (dmin.unsqueeze(-1) * mn.to(torch.float32)).unsqueeze(-1)
    return (dsc * q.reshape(n, 8, 32) - dmn).reshape(n, 256)


def dequantize_q6_k(packed: torch.Tensor) -> torch.Tensor:
    """Q6_K superblocks -> float32.  ``packed``: (n, 210) uint8 -> (n, 256)."""
    if packed.shape[-1] != 210:
        raise ValueError(f"Q6_K block must be 210 bytes, got {tuple(packed.shape)}")
    n = packed.shape[0]

    ql = packed[:, 0:128]
    qh = packed[:, 128:192]
    sc = packed[:, 192:208].view(torch.int8).to(torch.float32)  # (n, 16)
    d = packed[:, 208:210].view(torch.float16).to(torch.float32)  # (n, 1)

    halves = []
    for h in (0, 1):
        ql_h = ql[:, 64 * h: 64 * h + 64].reshape(n, 2, 32)
        qh_h = qh[:, 32 * h: 32 * h + 32]
        q1 = (ql_h[:, 0] & 0x0F) | ((qh_h & 0x03) << 4)
        q2 = (ql_h[:, 1] & 0x0F) | (((qh_h >> 2) & 0x03) << 4)
        q3 = (ql_h[:, 0] >> 4) | (((qh_h >> 4) & 0x03) << 4)
        q4 = (ql_h[:, 1] >> 4) | (((qh_h >> 6) & 0x03) << 4)
        q = torch.cat([q1, q2, q3, q4], dim=-1).to(torch.int8) - 32  # (n, 128)
        # per-weight scale: position p in the half belongs to sub-block p//16
        sc_half = sc[:, 8 * h: 8 * h + 8].unsqueeze(-1).expand(n, 8, 16).reshape(n, 128)
        halves.append(d * sc_half * q.to(torch.float32))
    return torch.cat(halves, dim=-1)


def dequantize_q8_0(packed: torch.Tensor) -> torch.Tensor:
    """Q8_0 blocks -> float32.  ``packed``: (n, 34) uint8 -> (n, 32)."""
    if packed.shape[-1] != 34:
        raise ValueError(f"Q8_0 block must be 34 bytes, got {tuple(packed.shape)}")
    d = packed[:, 0:2].view(torch.float16).to(torch.float32)
    x = packed[:, 2:34].view(torch.int8).to(torch.float32)
    return x * d


_DEQUANTIZERS = {Q4_K: dequantize_q4_k, Q5_K: dequantize_q5_k, Q6_K: dequantize_q6_k, Q8_0: dequantize_q8_0}


def dequantize_packed(packed: torch.Tensor, type_id: int, numel: int) -> torch.Tensor:
    """Dequantize a FLAT packed uint8 tensor into a fresh tensor.

    Quantized types come back as float32 (the dequant math runs in fp32);
    passthrough types are zero-copy views of ``packed`` in their native dtype.
    """
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed tensor must be uint8, got {packed.dtype}")
    if packed.dim() != 1:
        raise ValueError(f"packed tensor must be 1-D (flat), got {tuple(packed.shape)}")

    spec = _BLOCK_SPECS.get(type_id)
    if spec is not None:
        _, block_bytes, block_weights = spec
        n_blocks = -(-numel // block_weights)
        if packed.numel() != n_blocks * block_bytes:
            raise ValueError(
                f"{spec[0]}: {packed.numel()} packed bytes for {numel} weights "
                f"(expected {n_blocks * block_bytes})"
            )
        out = _DEQUANTIZERS[type_id](packed.reshape(n_blocks, block_bytes))
        return out.reshape(-1)[:numel]

    dt = _PASSTHROUGH.get(type_id)
    if dt is None:
        raise NotImplementedError(
            f"GGML type {type_id} ({type_name(type_id)}) is not supported by the dequant path"
        )
    if packed.numel() != numel * _itemsize(dt):
        raise ValueError(f"{type_name(type_id)}: {packed.numel()} bytes for {numel} elements")
    return packed.view(dt)


# -- GGUF container parsing -----------------------------------------------------

@dataclass
class GgufTensorInfo:
    """Tensor info table entry (offsets relative to the tensor-data section)."""

    name: str
    type: int
    shape: tuple[int, ...]
    offset: int

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        return packed_size(self.type, self.numel)


class GgufFile:
    """GGUF v1/v2/v3 reader: header + KV metadata + tensor info, mmap-backed.

    Packed bytes are served by :meth:`read_packed` (a copy out of the mmap, so
    cached tensors own their memory).  The mmap itself stays lazily paged.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")
        self.version: int = 0
        self.alignment: int = DEFAULT_ALIGNMENT
        self.metadata: dict[str, object] = {}
        self.tensors: list[GgufTensorInfo] = []
        self._by_name: dict[str, GgufTensorInfo] = {}
        self.data_offset: int = 0
        self._fh = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse()
        except BaseException:
            self.close()
            raise

    # -- parsing -------------------------------------------------------------

    @staticmethod
    def _read_string(buf, offs: int) -> tuple[str, int]:
        (length,) = struct.unpack_from("<Q", buf, offs)
        raw = bytes(buf[offs + 8: offs + 8 + length])
        return raw.decode("utf-8"), offs + 8 + length

    @staticmethod
    def _read_value(buf, offs: int, vtype: int) -> tuple[object, int]:
        if vtype == _KV_STRING:
            return GgufFile._read_string(buf, offs)
        if vtype == _KV_ARRAY:
            (etype,) = struct.unpack_from("<I", buf, offs)
            offs += 4
            (count,) = struct.unpack_from("<Q", buf, offs)
            offs += 8
            values = []
            for _ in range(count):
                value, offs = GgufFile._read_value(buf, offs, etype)
                values.append(value)
            return values, offs
        fmt = _KV_FORMATS.get(vtype)
        if fmt is None:
            raise ValueError(f"unknown GGUF KV type {vtype} at offset {offs}")
        size = struct.calcsize(fmt)
        (value,) = struct.unpack_from(fmt, buf, offs)
        return value, offs + size

    def _skip_kv(self, buf, offs: int, n_kv: int) -> int:
        for _ in range(n_kv):
            key, offs = self._read_string(buf, offs)
            (vtype,) = struct.unpack_from("<I", buf, offs)
            value, offs = self._read_value(buf, offs + 4, vtype)
            self.metadata[key] = value
        return offs

    def _parse(self) -> None:
        buf = self._mm
        magic, version = struct.unpack_from("<II", buf, 0)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: bad GGUF magic {magic:#010x} (expected {GGUF_MAGIC:#010x})")
        if version not in GGUF_VERSIONS:
            raise ValueError(f"{self.path}: unsupported GGUF version {version}")
        self.version = version

        if version == 1:  # legacy: 32-bit counts
            n_tensors, n_kv = struct.unpack_from("<II", buf, 8)
            offs = 16
        else:
            n_tensors, n_kv = struct.unpack_from("<QQ", buf, 8)
            offs = 24

        offs = self._skip_kv(buf, offs, n_kv)

        alignment = self.metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"{self.path}: invalid general.alignment {alignment!r}")
        self.alignment = alignment

        for _ in range(n_tensors):
            name, offs = self._read_string(buf, offs)
            (n_dims,) = struct.unpack_from("<I", buf, offs)
            offs += 4
            # dims are u64 (ggml_tensor.ne is int64_t; llama.cpp reads 8B/dim)
            dims = struct.unpack_from(f"<{n_dims}Q", buf, offs)
            offs += 8 * n_dims
            (type_id,) = struct.unpack_from("<I", buf, offs)
            offs += 4
            (offset,) = struct.unpack_from("<Q", buf, offs)
            offs += 8
            info = GgufTensorInfo(name=name, type=type_id, shape=tuple(int(d) for d in dims), offset=offset)
            self.tensors.append(info)
            self._by_name[name] = info  # duplicate names: last wins (keymap parity)

        # the tensor-data section starts at the next `alignment` boundary AFTER
        # the tensor-info array; per-tensor `offset`s are relative to it
        self.data_offset = (offs + alignment - 1) // alignment * alignment

        logger.debug(
            "gguf: %s — v%d, %d tensors, data at %d (align %d)",
            self.path.name, version, len(self.tensors), self.data_offset, alignment,
        )

    # -- access -----------------------------------------------------------------

    def __getitem__(self, name: str) -> GgufTensorInfo:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"{self.path.name}: no tensor {name!r}") from None

    def read_packed(self, info: GgufTensorInfo) -> torch.Tensor:
        """Flat uint8 CPU tensor with the tensor's packed bytes (owned copy)."""
        return self.read_packed_prefix(info, info.n_bytes)

    def read_packed_prefix(self, info: GgufTensorInfo, n_bytes: int) -> torch.Tensor:
        """First ``n_bytes`` of a tensor's packed bytes (owned copy).

        ``n_bytes`` is clamped to the tensor's packed size; useful for sampling
        the head of a large tensor without materializing the whole thing.
        """
        n_bytes = min(int(n_bytes), info.n_bytes)
        start = self.data_offset + info.offset
        if start + n_bytes > len(self._mm):
            raise ValueError(f"{self.path.name}: tensor {info.name!r} runs past EOF")
        arr = np.frombuffer(self._mm, dtype=np.uint8, count=n_bytes, offset=start)
        return torch.from_numpy(arr.copy())

    def read_tensor(self, info: GgufTensorInfo) -> torch.Tensor:
        """Dequantized tensor (fresh; fp32 for quant types, native view otherwise).

        Returned reshaped to the PyTorch logical layout: GGUF stores dims with
        ``ne[0]`` fastest-varying, so the natural tensor shape is the GGUF dims
        in reverse order (``tuple(reversed(info.shape))``).
        """
        flat = dequantize_packed(self.read_packed(info), info.type, info.numel)
        return flat.reshape(tuple(reversed(info.shape)))

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:  # pragma: no cover - best effort
            pass
        self._fh.close()

    def __enter__(self) -> "GgufFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()