"""Prompt enhancement — an opt-in quality default for terse prompts.

SDXL-Lightning (and SDXL generally) produces much better geometry from a
descriptive prompt than a bare "banana": a 4-step, guidance-free distilled
sampler has no negative prompt to correct warped anatomy, so the prompt has
to do that work. ``enhance_prompt`` appends a neutral quality tag to a
*terse* prompt — one that is short and carries no quality/lighting/medium
keywords — and leaves everything else untouched.

Off by default (the engine's contract is "prompt in, prompt out"). Enable
with the ``DARLUN_PROMPT_ENHANCE`` env var:

    unset / '' / 0 / off / no / false   → disabled
    1 / on / yes / true                 → append the default suffix
    <anything else>                     → append that literal string

The transformation is a pure function of the prompt and the configured
suffix, applied at the CLI/HTTP boundary *before* embedding-cache keying, so
determinism (same seed + prompt → identical image) is unaffected.
"""

from __future__ import annotations

import os

# Neutral quality booster — works across subjects (object/photo/illustration).
DEFAULT_SUFFIX = "highly detailed, sharp focus, professional quality"

# Quality/medium/lighting keywords: a prompt already carrying one is treated
# as descriptive enough — appending would double-stack and waste 77-token
# budget. Also makes enhancement idempotent (the suffix contains several of
# these words).
_QUALITY_KEYWORDS = (
    "detailed", "sharp", "quality", "highly", "masterpiece", "best",
    "4k", "8k", "hd", "professional", "photo", "photograph", "studio",
    "realistic", "hyperreal", "intricate", "vivid", "crisp", "focus",
    "lighting", "render", "painting", "illustration", "portrait",
)

_TENSE_WORD_COUNT = 8


def _enabled() -> str | None:
    """Resolve the configured suffix ('' → disabled), or None for 'not set'."""
    raw = os.environ.get("DARLUN_PROMPT_ENHANCE", "")
    if raw == "":
        return None
    low = raw.strip().lower()
    if low in ("0", "off", "no", "false"):
        return None
    if low in ("1", "on", "yes", "true"):
        return DEFAULT_SUFFIX
    return raw.strip()


def is_descriptive(prompt: str) -> bool:
    """True when a prompt already reads as descriptive — skip enhancement."""
    words = prompt.split()
    if len(words) >= _TENSE_WORD_COUNT:
        return True
    lowered = prompt.lower()
    return any(kw in lowered for kw in _QUALITY_KEYWORDS)


def enhance_prompt(prompt: str, *, suffix: str | None = None) -> str:
    """Append the quality suffix to a terse prompt.

    ``suffix`` overrides the env-configured value (used by tests); when
    ``None`` the ``DARLUN_PROMPT_ENHANCE`` env var decides. Returns the prompt
    unchanged when disabled, empty, or already descriptive."""
    if suffix is None:
        suffix = _enabled()
    if not suffix or not prompt or not prompt.strip():
        return prompt
    if is_descriptive(prompt):
        return prompt
    p = prompt.rstrip()
    sep = "" if p.endswith((",", ";", ":")) else ","
    return f"{p}{sep} {suffix}"
