"""Resolution-aware workspace budgeting (spec §7.7).

Attention cost scales with latent tokens. Before a generation starts we
compute the resident-set + workspace cost for the requested resolution and
**refuse with the number** if it exceeds headroom — never OOM at runtime.

Estimates are deliberately conservative and documented; the point of the
module is the refuse-with-numbers contract, not a cycle-accurate model.
"""

from __future__ import annotations

from dataclasses import dataclass

SIZE_MULTIPLE = 64  # spec §8: width/height multiples of 64


@dataclass(frozen=True)
class ModelBudget:
    """Static memory profile of a model, from the catalog."""

    name: str
    weights_bytes: int          # resident DiT + TE + VAE + TAESD
    cuda_context_bytes: int = 1 << 30   # ~1GB context + allocator slack (spec §5)
    workspace_factor: float = 8.0       # bytes per (token × hidden) activation unit
    latent_spatial: int = 8      # VAE downsample (SDXL/FLUX=8, SANA=32)
    patch: int = 2               # latent patchify (FLUX/SANA=2, SDXL UNet=1)


def is_valid_size(width: int, height: int, multiple: int = SIZE_MULTIPLE) -> bool:
    return width > 0 and height > 0 and width % multiple == 0 and height % multiple == 0


def latent_tokens(width: int, height: int, budget: ModelBudget) -> int:
    """Image tokens the DiT attends over at this resolution."""
    lh = height // (budget.latent_spatial * budget.patch)
    lw = width // (budget.latent_spatial * budget.patch)
    return lh * lw


def attention_workspace_bytes(tokens: int, hidden: int, dtype_bytes: int = 2,
                              factor: float = 8.0) -> int:
    """Upper-bound workspace for attention + activations at this token count.

    Q/K/V projections + attention scores + FFN intermediates, all resident
    simultaneously in the worst case; ``factor`` absorbs the per-model slack.
    """
    return int(factor * tokens * hidden * dtype_bytes)


@dataclass(frozen=True)
class BudgetCheck:
    ok: bool
    width: int
    height: int
    tokens: int
    workspace_mb: float
    resident_mb: float
    headroom_mb: float
    reason: str | None = None


def check_generation(width: int, height: int, headroom_bytes: int,
                     budget: ModelBudget, hidden: int) -> BudgetCheck:
    """Full pre-flight: size validity + workspace vs headroom, with numbers."""
    head_mb = headroom_bytes / 2**20
    if not is_valid_size(width, height):
        return BudgetCheck(False, width, height, 0, 0.0, 0.0, head_mb,
                           reason=f"dimensions must be positive multiples of {SIZE_MULTIPLE}")
    tokens = latent_tokens(width, height, budget)
    ws = attention_workspace_bytes(tokens, hidden, factor=budget.workspace_factor)
    resident = budget.weights_bytes + budget.cuda_context_bytes
    ok = ws <= headroom_bytes
    reason = None
    if not ok:
        reason = (f"{width}x{height} refused: needs {ws / 2**20:.0f}MB workspace "
                  f"({tokens} latent tokens) but headroom is {head_mb:.0f}MB. "
                  f"Lower the resolution.")
    return BudgetCheck(
        ok=ok, width=width, height=height, tokens=tokens,
        workspace_mb=ws / 2**20,
        resident_mb=resident / 2**20,
        headroom_mb=head_mb,
        reason=reason,
    )