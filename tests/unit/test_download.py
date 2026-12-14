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