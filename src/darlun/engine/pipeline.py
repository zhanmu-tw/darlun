"""Pipeline protocol + phase timing (spec §3/§9).

Every engine (SDXL-Lightning, FLUX.1-schnell, SANA) implements ``Pipeline``;
``generate_timed`` wraps it with the spec's phase breakdown — encode /
denoise / decode / overhead — and emits the headline JSONL line.

The protocol is deliberately small: ``encode`` returns embeddings (cacheable),
``denoise`` runs the step loop (reporting per-step times via ``step_cb``),
``decode`` turns latents into an image. TAESD draft decoding and the embedding
cache live *around* this protocol (M2/M3), not inside it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable

import torch
from PIL import Image


@runtime_checkable
class Pipeline(Protocol):
    name: str
    steps_default: int
    max_steps: int

    def encode(self, prompt: str, **kw) -> tuple[torch.Tensor, ...]:
        """Prompt → conditioning embeddings (tuple of device tensors, e.g.
        ``(t5_embeds,)`` or ``(t5_embeds, clip_pool)`` — cacheable as-is)."""
        ...

    def denoise(self, embeds: Any, *, seed: int, steps: int, width: int,
                height: int, step_cb: Callable[[int, float], None] | None = None) -> Any:
        """Embeddings → final latents. ``step_cb(i, dt_s)`` per denoise step."""
        ...

    def decode(self, latents: Any) -> Image.Image:
        """Latents → PIL image (full VAE; TAESD drafts bypass this)."""
        ...


@dataclass
class GenerationResult:
    image: Image.Image
    seed: int
    steps: int
    width: int
    height: int
    encode_s: float = 0.0
    denoise_s: float = 0.0
    decode_s: float = 0.0
    overhead_s: float = 0.0
    total_s: float = 0.0
    per_step_s: list[float] = field(default_factory=list)
    cache_hit: bool = False
    vram_peak_mb: int = 0

    def headline(self) -> dict:
        """The spec §9 one-liner: time_to_first_pixel, time_to_final_image,
        host_rss_mb, pcie_mb_per_step (RSS/PCIe filled by the caller — the
        protocol doesn't own telemetry sources)."""
        return {
            "time_to_first_pixel": round(self.encode_s + self.denoise_s + self.decode_s, 3),
            "time_to_final_image": round(self.total_s, 3),
            "encode_s": round(self.encode_s, 3),
            "denoise_s": round(self.denoise_s, 3),
            "decode_s": round(self.decode_s, 3),
            "overhead_s": round(self.overhead_s, 3),
            "steps": self.steps,
            "per_step_s": [round(t, 3) for t in self.per_step_s],
            "seed": self.seed,
            "size": f"{self.width}x{self.height}",
            "cache_hit": self.cache_hit,
            "vram_peak_mb": self.vram_peak_mb,
        }


def generate_timed(pipe: Pipeline, prompt: str, *, seed: int, steps: int | None = None,
                   width: int = 1024, height: int = 1024, cache=None,
                   metrics=None, phase_cb=None, **encode_kw) -> GenerationResult:
    """Run encode → denoise → decode with phase timing + JSONL emission.

    ``cache``: EmbeddingCache for repeat prompts (spec §7.5: a cache hit skips
    text encoding entirely). Defaults to the pipeline's own ``cache`` attribute
    when it has one, so callers don't have to wire it by hand.

    ``phase_cb(phase, step, total)``: coarse progress hook for job queues /
    dashboards. Phases: ``encode`` (skipped on cache hit), ``denoise`` (once
    per step, ``step`` 0-based), ``decode``.
    """
    from .watchdog import read_rss_mb

    if cache is None:
        cache = getattr(pipe, "cache", None)
    steps = steps if steps is not None else pipe.steps_default
    if steps > getattr(pipe, "max_steps", 8):
        raise ValueError(f"steps={steps} exceeds max {getattr(pipe, 'max_steps', 8)} "
                         f"(spec: never >8 — breaks the latency budget)")
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    key = None
    embeds = None
    cache_hit = False
    if cache is not None:
        key = cache.key(prompt, **encode_kw)
        cached = cache.get(key)
        if cached is not None:
            embeds = cached
            cache_hit = True
    if embeds is None:
        if phase_cb is not None:
            phase_cb("encode", 0, 1)
        embeds = pipe.encode(prompt, **encode_kw)
        if cache is not None and key is not None:
            cache.put(key, tuple(embeds))
    encode_s = time.perf_counter() - t0

    per_step: list[float] = []

    def _step(i: int, dt: float) -> None:
        per_step.append(dt)
        if phase_cb is not None:
            phase_cb("denoise", i, steps)

    t0 = time.perf_counter()
    latents = pipe.denoise(embeds, seed=seed, steps=steps, width=width, height=height,
                           step_cb=_step)
    denoise_s = time.perf_counter() - t0

    if phase_cb is not None:
        phase_cb("decode", 0, 1)
    t0 = time.perf_counter()
    image = pipe.decode(latents)
    decode_s = time.perf_counter() - t0

    total_s = time.perf_counter() - t_total
    res = GenerationResult(
        image=image, seed=seed, steps=steps, width=width, height=height,
        encode_s=encode_s, denoise_s=denoise_s, decode_s=decode_s,
        overhead_s=max(0.0, total_s - encode_s - denoise_s - decode_s),
        total_s=total_s, per_step_s=per_step, cache_hit=cache_hit,
        vram_peak_mb=(torch.cuda.max_memory_allocated() // 2**20
                      if torch.cuda.is_available() else 0),
    )
    rss = read_rss_mb()
    if metrics is not None:
        metrics.generation(model=getattr(pipe, "name", "?"),
                           time_to_first_pixel=res.headline()["time_to_first_pixel"],
                           time_to_final_image=res.headline()["time_to_final_image"],
                           host_rss_mb=rss.get("vmrss", 0), host_rss_anon_mb=rss.get("rssanon", 0),
                           pcie_mb_per_step=0.0,  # structural: weights resident, loop is copy-free
                           **{k: v for k, v in res.headline().items()
                              if k not in ("time_to_first_pixel", "time_to_final_image")})
    return res