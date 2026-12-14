"""Resolution budgeting — refuse with numbers, never OOM (spec §7.7)."""

from darlun.engine.budget import (
    SIZE_MULTIPLE,
    ModelBudget,
    attention_workspace_bytes,
    check_generation,
    is_valid_size,
    latent_tokens,
)

FLUX = ModelBudget(name="flux-schnell", weights_bytes=16_300_000_000,
                   cuda_context_bytes=1 << 30, latent_spatial=8, patch=2)
SDXL = ModelBudget(name="sdxl-lightning", weights_bytes=6_600_000_000,
                   cuda_context_bytes=1 << 30, latent_spatial=8, patch=1)


def test_is_valid_size():
    assert is_valid_size(1024, 1024)
    assert is_valid_size(768, 1344)
    assert not is_valid_size(1000, 1024)   # not a multiple of 64
    assert not is_valid_size(0, 1024)
    assert not is_valid_size(-64, 1024)


def test_latent_tokens_flux_1024():
    assert latent_tokens(1024, 1024, FLUX) == 4096   # (1024/16)²
    assert latent_tokens(768, 768, FLUX) == 2304


def test_latent_tokens_sdxl_conservative():
    assert latent_tokens(1024, 1024, SDXL) == 16384  # patch=1 → upper bound


def test_workspace_scales_with_tokens():
    small = attention_workspace_bytes(2304, 3072)
    big = attention_workspace_bytes(4096, 3072)
    assert big > small


def test_check_passes_with_headroom():
    check = check_generation(1024, 1024, headroom_bytes=10 << 30, budget=FLUX, hidden=3072)
    assert check.ok
    assert check.tokens == 4096
    assert check.reason is None


def test_check_refusal_carries_numbers():
    check = check_generation(1024, 1024, headroom_bytes=100 << 20, budget=FLUX, hidden=3072)
    assert not check.ok
    # the refusal must state the cost and the headroom — spec: "say so with the number"
    assert "refused" in check.reason
    assert f"{check.workspace_mb:.0f}MB" in check.reason
    assert f"{check.headroom_mb:.0f}MB" in check.reason


def test_check_invalid_size():
    check = check_generation(1000, 1024, headroom_bytes=1 << 30, budget=FLUX, hidden=3072)
    assert not check.ok
    assert str(SIZE_MULTIPLE) in check.reason