"""Boundary config — operator knobs shared by the CLI and HTTP server.

Policy lives at the boundary (CLI/server), not the engine core. These read
the process environment and are the single source of truth for the knobs
that aren't plain argparse defaults, so the CLI and server can't drift.
"""

from __future__ import annotations

import os

MAX_STEPS = 8  # spec §4: never offer a >8-step model in v1


def default_steps() -> int:
    """``DARLUN_STEPS`` env → int, default 8.

    Range validation (1..``MAX_STEPS``) is the CLI/server validators' job, so
    an out-of-range value fails loud rather than being silently clamped. A
    non-integer value falls back to the default (config typo, not a crash)."""
    try:
        return int(os.environ.get("DARLUN_STEPS", "8"))
    except (TypeError, ValueError):
        return 8
