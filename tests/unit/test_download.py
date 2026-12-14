"""Download flow — source resolution + variant gating (no network in tests)."""

import pytest

from darlun.engine.download import Source, download_model, resolve_sources

ENTRY = {
    "display": "test-model",
    "variants": {
        "q8": {"sources": [
            {"repo": "org/a", "file": "a-Q8.gguf", "format": "gguf", "bytes": 100, "verified": True},
            {"repo": "org/b", "file": "te.safetensors", "format": "safetensors"},
        ]},
        "fp16": {"sources": [{"repo": "org/a", "file": "a.safetensors"}]},
        "w4a4": {"status": "pending-m0", "sources": [{"repo": "org/c", "file": "x"}]},
    },
}


def test_resolve_default_variant_is_first_declared():
    srcs = resolve_sources(ENTRY)
    assert [s.name for s in srcs] == ["a-Q8.gguf", "te.safetensors"]
    assert srcs[0].fmt == "gguf"


def test_resolve_explicit_variant():
    srcs = resolve_sources(ENTRY, variant="fp16")
    assert [s.name for s in srcs] == ["a.safetensors"]


def test_unknown_variant_raises():
    with pytest.raises(KeyError, match="unknown variant"):
        resolve_sources(ENTRY, variant="q2")


def test_pending_variant_refused():
    with pytest.raises(KeyError, match="pending-m0"):
        resolve_sources(ENTRY, variant="w4a4")


def test_source_without_file_raises():
    bad = {"variants": {"v": {"sources": [{"repo": "org/x"}]}}}
    with pytest.raises(KeyError, match="no file"):
        resolve_sources(bad)


def test_download_verifies_and_returns_paths(tmp_path, monkeypatch):
    import hashlib
    calls = []
    want = hashlib.sha256(b"weights-bytes").hexdigest()

    def fake_hf_download(repo, filename, token=None, cache_dir=None, **kw):
        calls.append((repo, filename))
        p = tmp_path / "cache" / repo.replace("/", "__") / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"weights-bytes")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", fake_hf_download)
    monkeypatch.setattr("darlun.engine.download._hf_sha256", lambda repo, fn: want)
    paths = download_model(ENTRY, tmp_path / "dest", verify=True)
    assert len(paths) == 2
    assert [p.name for p in paths] == ["a-Q8.gguf", "te.safetensors"]
    assert calls == [("org/a", "a-Q8.gguf"), ("org/b", "te.safetensors")]


def test_checksum_mismatch_deletes_and_raises(tmp_path, monkeypatch):
    def fake_hf_download(repo, filename, token=None, cache_dir=None, **kw):
        p = tmp_path / "corrupt.bin"
        p.write_bytes(b"bad-weights")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", fake_hf_download)
    monkeypatch.setattr("darlun.engine.download._hf_sha256", lambda repo, fn: "0" * 64)
    with pytest.raises(IOError, match="sha256 mismatch"):
        download_model(ENTRY, tmp_path / "dest", variant="fp16", verify=True)
    assert not (tmp_path / "corrupt.bin").exists()  # corrupt file removed


def test_verify_can_be_skipped(tmp_path, monkeypatch):
    def fake_hf_download(repo, filename, token=None, cache_dir=None, **kw):
        p = tmp_path / "x.bin"
        p.write_bytes(b"x")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", fake_hf_download)
    paths = download_model(ENTRY, tmp_path / "dest", variant="fp16", verify=False)
    assert len(paths) == 1


def test_dest_none_uses_default_hf_cache(tmp_path, monkeypatch):
    """Pipeline path: dest=None → huggingface_hub's own cache (HF_HOME),
    so the engine reuses the operator's existing cache instead of
    re-downloading."""
    seen = {}

    def fake_hf_download(repo, filename, token=None, cache_dir=None, **kw):
        seen["cache_dir"] = cache_dir
        p = tmp_path / "y.bin"
        p.write_bytes(b"y")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", fake_hf_download)
    download_model(ENTRY, dest=None, variant="fp16", verify=False)
    assert seen["cache_dir"] is None


def test_transient_failure_retries_then_succeeds(tmp_path, monkeypatch):
    attempts = {"n": 0}

    def flaky(repo, filename, token=None, cache_dir=None, **kw):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("CDN hung")
        p = tmp_path / "z.bin"
        p.write_bytes(b"z")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", flaky)
    monkeypatch.setattr("darlun.engine.download.time.sleep", lambda s: None)
    paths = download_model(ENTRY, dest=None, variant="fp16", verify=False)
    assert len(paths) == 1 and attempts["n"] == 3


def test_persistent_failure_raises_after_retries(tmp_path, monkeypatch):
    def dead(repo, filename, token=None, cache_dir=None, **kw):
        raise ConnectionError("CDN down")

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", dead)
    monkeypatch.setattr("darlun.engine.download.time.sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        download_model(ENTRY, dest=None, variant="fp16", verify=False, retries=3)


def test_cached_file_skips_checksum(tmp_path, monkeypatch):
    """Verify happens at download time, not every cold start: a file already
    in the HF cache is trusted (no 7GB re-hash per boot)."""
    import darlun.engine.download as dl

    def fake_cached(repo, filename, cache_dir=None, **kw):
        return str(tmp_path / "cached.bin")

    def boom(*a, **kw):
        raise AssertionError("checksum probe must not run for cached files")

    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", fake_cached)
    monkeypatch.setattr(dl, "try_to_load_from_cache", fake_cached, raising=False)
    monkeypatch.setattr(dl, "_hf_sha256", boom)

    def fake_hf_download(repo, filename, token=None, cache_dir=None, **kw):
        p = tmp_path / "cached.bin"
        p.write_bytes(b"c")
        return str(p)

    monkeypatch.setattr("darlun.engine.download.hf_hub_download", fake_hf_download)
    paths = download_model(ENTRY, dest=None, variant="fp16", verify=True)
    assert len(paths) == 1