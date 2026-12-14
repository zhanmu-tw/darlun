"""First-run model download (spec §6.1–2): resolve → fetch → verify.

Downloads only the files a variant actually needs (no all-in-one bundles —
those stage everything through RAM, spec §6.1), then verifies sha256 against
the HF metadata (spec §6.2). Checksumming a 20GB file costs minutes of disk
read, so it's on by default with an explicit escape hatch.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, model_info

# The HF CDN stalls under load (observed 2026-12-14: hung connections, no
# progress for 40min). hf_hub_download resumes from .incomplete, so retrying
# is cheap; give up loudly only after this many attempts.
DOWNLOAD_RETRIES = 5
RETRY_BACKOFF_S = 5.0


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


def _fetch_with_retries(repo: str, filename: str, token: str | None,
                        cache_dir: str | None, retries: int = DOWNLOAD_RETRIES):
    """hf_hub_download with resume-on-stall retries (CDN hangs are routine).

    A hung connection raises (read timeout); hf_hub_download resumes from
    the .incomplete partial, so each retry continues where it died.
    """
    import os
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # stall → error in 60s
    # hf_transfer (pip install hf_transfer) = parallel-chunk downloader; it
    # defeats the single-connection CDN stalls that hang plain httpx. Opt-in:
    # no-op (with a warning) when the package isn't installed.
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return hf_hub_download(repo, filename, token=token, cache_dir=cache_dir)
        except Exception as e:  # noqa: BLE001 — any transfer error is retryable
            last = e
            if attempt < retries:
                time.sleep(RETRY_BACKOFF_S * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: "
                       f"{repo}/{filename}: {last}") from last


def download_model(entry: dict, dest: str | Path | None = None,
                   variant: str | None = None, token: str | None = None,
                   verify: bool = True, retries: int = DOWNLOAD_RETRIES) -> list[Path]:
    """Fetch every source of a variant; return local paths in catalog order.

    ``dest=None`` (default) → the standard HF cache (HF_HOME / ~/.cache), so
    the engine reuses whatever the operator's cache already holds. A ``dest``
    is an isolated cache root (files land under ``dest/_hf``).

    Checksums verify at *download* time only — an already-cached file is
    trusted (re-hashing 7GB on every cold start would be its own tax).

    Raises on missing layout, pending variants, persistent transfer failure,
    or checksum mismatch — never silently serves a corrupt/partial weight
    file (spec §6.2).
    """
    from huggingface_hub import try_to_load_from_cache

    cache_dir = None
    if dest is not None:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        cache_dir = str(dest / "_hf")
    out: list[Path] = []
    for src in resolve_sources(entry, variant):
        already = try_to_load_from_cache(src.repo, src.filename,
                                         cache_dir=cache_dir) is not None
        path = Path(_fetch_with_retries(src.repo, src.filename, token, cache_dir,
                                        retries=retries))
        if verify and not already:
            want = _hf_sha256(src.repo, src.filename)
            if want:
                got = _sha256(path)
                if got != want:
                    path.unlink(missing_ok=True)
                    raise IOError(f"{src.repo}/{src.filename}: sha256 mismatch "
                                  f"(want {want[:12]}…, got {got[:12]}…)")
        out.append(path)
    return out