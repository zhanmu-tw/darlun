"""FLUX.3 flow-match Euler schedule (KLEIN-PLAN.md §3.4).

Ground truth: diffusers ``main`` ``FlowMatchEulerDiscreteScheduler`` as wired
by the FLUX.3 modular pipeline (``Flux3SetTimestepsStep``, shift = 6.93). Unlike
Qwen-Image's dynamic-mu + terminal-stretch schedule (flow_match_euler.py), FLUX.3
uses a **constant** shift ``6.93`` and no terminal stretch:

    sigmas = linspace(1.0, 1/steps, steps)            (float32)
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = sigmas * 1000                          (appended terminal 0 to sigmas)

The transformer consumes ``timestep = t / 1000`` (the shifted sigma, in [0,1]);
a flow-map (distilled) transformer additionally receives ``target_timestep`` =
the next shifted sigma (0 after the last step). The Euler update is the plain
flow-match step: ``x += (sigma_next - sigma) * velocity`` in float32.
"""

from __future__ import annotations

import numpy as np
import torch

FLUX3_SHIFT = 6.93
FLUX3_NUM_TRAIN_TIMESTEPS = 1000


class Flux3Schedule:
    """Stateless FLUX.3 flow-match Euler schedule (constant shift 6.93).

    Usage::

        sched = Flux3Schedule()
        timesteps, sigmas = sched.set_timesteps(num_inference_steps=16, device=device)
        for i in range(num_inference_steps):
            t = timesteps[i]
            target = (timesteps[i + 1] / 1000) if i + 1 < len(timesteps) else 0  # flow-map only
            velocity = transformer(latents, embeds, t / 1000, ..., target_timestep=target)
            latents = sched.step(velocity, latents, sigmas[i], sigmas[i + 1])
    """

    def __init__(self, shift: float = FLUX3_SHIFT, num_train_timesteps: int = FLUX3_NUM_TRAIN_TIMESTEPS):
        self.shift = float(shift)
        self.num_train_timesteps = num_train_timesteps

    @classmethod
    def from_config_dict(cls, config: dict) -> "Flux3Schedule":
        """Build from a HF scheduler_config.json dict (``shift`` key)."""
        return cls(
            shift=config.get("shift", FLUX3_SHIFT),
            num_train_timesteps=config.get("num_train_timesteps", FLUX3_NUM_TRAIN_TIMESTEPS),
        )

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(timesteps (steps,) float32, sigmas (steps+1,) float32)``.

        ``timesteps`` = shifted sigmas * 1000; ``sigmas`` carries a terminal 0
        appended (the scheduler's ``self.sigmas``, indexed by ``step``).
        """
        # diffusers Flux3SetTimestepsStep computes the grid in float64 then the
        # scheduler casts to float32 before the shift — mirror that exactly.
        sigmas = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).astype(np.float32)
        if self.shift != 1.0:
            sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

        sigmas_t = torch.from_numpy(sigmas).to(dtype=torch.float32, device=device)
        timesteps = sigmas_t * self.num_train_timesteps
        sigmas_t = torch.cat([sigmas_t, torch.zeros(1, device=sigmas_t.device, dtype=torch.float32)])
        return timesteps, sigmas_t

    @staticmethod
    def step(
        model_output: torch.Tensor,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
    ) -> torch.Tensor:
        """One Euler step (diffusers ``step``, stochastic_sampling=False path).

        fp32 upcast for the update, cast back to model_output dtype.
        """
        sample = sample.to(torch.float32)
        dt = sigma_next - sigma
        prev_sample = sample + dt * model_output
        return prev_sample.to(model_output.dtype)
