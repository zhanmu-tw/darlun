"""First-run model download (spec §6.1–2): resolve → fetch → verify.

Downloads only the files a variant actually needs (no all-in-one bundles —
those stage everything through RAM, spec §6.1), then verifies sha256 against
the HF metadata (spec §6.2). Checksumming a 20GB file costs minutes of disk
read, so it's on by default with an explicit escape hatch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, model_info


@dataclass(frozen=True)
class Source:
    repo: str
    filename: str
    fmt: str            # safetensors | gguf
    bytes: int = 0
    verified: bool = False

    @property
    def name(self) -> str:
        return Path(self.filename).name


def resolve_sources(entry: dict, variant: str | None = None) -> list[Source]:
    """Catalog entry + variant → list of (repo, file) fetches."""
    variants = entry.get("variants", {})
    if not variants:
        raise KeyError(f"model has no variants: {entry.get('display', '?')}")
    if variant is None:
        # default variant: the first declared (catalog order = preference)
        variant = next(iter(variants))
    if variant not in variants:
        raise KeyError(f"unknown variant {variant!r}; have {sorted(variants)}")
    v = variants[variant]
    if v.get("status", "").startswith("pending"):
        raise KeyError(f"variant {variant!r} is {v['status']} — not shippable yet "
                       f"(see FLASH-PLAN.md §8)")
    sources = []
    for s in v.get("sources", []):
        if "file" not in s:
            raise KeyError(f"{variant}: source {s.get('repo')} has no file "
                           f"(layout unverified — resolve before download)")
        sources.append(Source(repo=s["repo"], filename=s["file"],
                              fmt=s.get("format", "safetensors"),
                              bytes=int(s.get("bytes", 0)),
                              verified=bool(s.get("verified", False))))
    return sources


def _sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _hf_sha256(repo: str, filename: str) -> str | None:
    """sha256 from HF's LFS metadata; None when unavailable (non-LFS file)."""
    info = model_info(repo, files_metadata=True)
    for sib in info.siblings:
        if sib.rfilename == filename and sib.lfs:
            return sib.lfs.sha256
    return None


def download_model(entry: dict, dest: str | Path, variant: str | None = None,
                   token: str | None = None, verify: bool = True) -> list[Path]:
    """Fetch every source of a variant into ``dest`` (HF cache layout).

    Returns the local file paths in catalog order. Raises on missing layout,
    pending variants, or checksum mismatch — never silently serves a
    corrupt/partial weight file (spec §6.2).
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for src in resolve_sources(entry, variant):
        path = Path(hf_hub_download(src.repo, src.filename, token=token,
                                    cache_dir=str(dest / "_hf")))
        if verify:
            want = _hf_sha256(src.repo, src.filename)
            if want:
                got = _sha256(path)
                if got != want:
                    path.unlink(missing_ok=True)
                    raise IOError(f"{src.repo}/{src.filename}: sha256 mismatch "
                                  f"(want {want[:12]}…, got {got[:12]}…)")
        out.append(path)
    return out