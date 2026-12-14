"""CLI — spec §8 surface: validation, quality→model mapping, lean startup."""

import subprocess
import sys

import pytest

from darlun.cli import MAX_STEPS, build_parser, resolve_model, run_generation, validate


def _parse(*argv):
    return build_parser().parse_args(list(argv))


def test_defaults_match_spec():
    a = _parse("cat")
    assert a.model == "auto"
    assert a.quality == "high"
    assert a.width == 1024 and a.height == 1024
    assert a.steps == 8
    assert a.api is False


def test_prompt_words_join():
    a = _parse("a", "purple", "cat")
    assert " ".join(a.prompt) == "a purple cat"


@pytest.mark.parametrize("quality,model", [
    ("high", "flux-schnell"),
    ("fast", "sdxl-lightning"),
    ("draft", "sana"),
])
def test_quality_maps_to_model(quality, model):
    a = _parse("cat", "--quality", quality)
    name, entry = resolve_model(a)
    assert name == model
    assert entry["steps"] <= MAX_STEPS


def test_explicit_model_overrides_quality():
    a = _parse("cat", "--quality", "draft", "--model", "flux-schnell")
    name, _ = resolve_model(a)
    assert name == "flux-schnell"


def test_steps_cap_enforced():
    a = _parse("cat", "--steps", "9")
    name, entry = resolve_model(a)
    with pytest.raises(SystemExit, match="steps"):
        validate(a, name, entry)


def test_steps_zero_rejected():
    a = _parse("cat", "--steps", "0")
    name, entry = resolve_model(a)
    with pytest.raises(SystemExit):
        validate(a, name, entry)


def test_steps_within_cap_ok():
    a = _parse("cat", "--steps", "4")
    name, entry = resolve_model(a)
    validate(a, name, entry)  # no raise


@pytest.mark.parametrize("w,h", [(1000, 1024), (1024, 100), (0, 1024), (-64, 1024)])
def test_bad_sizes_rejected(w, h):
    a = _parse("cat", "--width", str(w), "--height", str(h))
    name, entry = resolve_model(a)
    with pytest.raises(SystemExit, match="multiples"):
        validate(a, name, entry)


def test_valid_sizes_pass():
    for w, h in [(1024, 1024), (768, 1344), (64, 64)]:
        a = _parse("cat", "--width", str(w), "--height", str(h))
        name, entry = resolve_model(a)
        validate(a, name, entry)


def test_cli_import_does_not_pull_torch():
    """Lean startup: `flash --help` must not pay CUDA/torch import cost
    (spec §6: warm-to-ready discipline starts at process start)."""
    code = ("import sys; import darlun.cli; "
            "assert 'torch' not in sys.modules, 'cli pulled torch at import'; "
            "print('lean')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "lean" in out.stdout


def test_api_needs_no_prompt():
    """`flash --api` (the server mode) must parse with no prompt — the
    container entrypoint depends on this."""
    a = build_parser().parse_args(["--api"])
    assert a.api is True
    assert a.prompt == []


def test_serve_alias_maps_to_api():
    """`flash serve` is a readable alias for `flash --api`."""
    # replicate main()'s dispatch, then parse
    argv = ["serve", "--port", "9000"]
    if argv and argv[0] == "serve":
        argv = ["--api", *argv[1:]]
    a = build_parser().parse_args(argv)
    assert a.api is True
    assert a.port == 9000


def test_generation_requires_prompt():
    """Bare `flash` (no prompt, no --api) is a usage error, not an empty gen."""
    a = build_parser().parse_args([])
    assert a.prompt == [] and a.api is False
    with pytest.raises(SystemExit, match="prompt is required"):
        run_generation(a)


def test_env_vars_set_defaults(monkeypatch):
    """DARLUN_* env vars back the argparse defaults (qengine-style config)."""
    monkeypatch.setenv("DARLUN_MODEL", "sdxl-lightning")
    monkeypatch.setenv("DARLUN_HOST", "0.0.0.0")
    monkeypatch.setenv("DARLUN_PORT", "9000")
    monkeypatch.setenv("DARLUN_VARIANT", "fp16")
    monkeypatch.setenv("DARLUN_STEPS", "6")
    a = build_parser().parse_args([])
    assert a.model == "sdxl-lightning"
    assert a.host == "0.0.0.0"
    assert a.port == 9000
    assert a.variant == "fp16"
    assert a.steps == 6


def test_cli_flag_overrides_env(monkeypatch):
    monkeypatch.setenv("DARLUN_MODEL", "sdxl-lightning")
    a = build_parser().parse_args(["cat", "--model", "sana"])
    assert a.model == "sana"          # explicit flag beats env


def test_unset_env_keeps_defaults(monkeypatch):
    for var in ("DARLUN_MODEL", "DARLUN_QUALITY", "DARLUN_HOST", "DARLUN_PORT",
                "DARLUN_STEPS", "DARLUN_PROMPT_ENHANCE"):
        monkeypatch.delenv(var, raising=False)
    a = build_parser().parse_args(["cat"])
    assert a.model == "auto"
    assert a.quality == "high"
    assert a.host == "127.0.0.1"
    assert a.port == 8080
    assert a.steps == 8