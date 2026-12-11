"""Flow-match Euler sampler — mirrors diffusers FlowMatchEulerDiscreteScheduler
for Qwen-Image's scheduler_config.json (DESIGN.md §4.4).

Verified formula chain (diffusers 0.43 scheduling_flow_match_euler_discrete.py +
QwenImagePipeline.__call__):

1. Pipeline-level default sigmas: ``linspace(1.0, 1/steps, steps)`` (float32)
2. Dynamic mu from packed-sequence length:
   ``mu = calculate_shift(image_seq_len, 256, 8192, 0.5, 0.9)``
3. Exponential time shift: ``sigma' = exp(mu) / (exp(mu) + (1/sigma - 1))``
4. Terminal stretch (shift_terminal=0.02, LTX-Video recipe):
   ``sigma'' = 1 - (1 - sigma') * (1 - shift_terminal) / (1 - sigma'[-1])``
5. ``timesteps = sigmas * num_train_timesteps``; terminal 0 appended to sigmas
6. Euler step: ``x_next = (x.float() + (sigma_next - sigma) * model_output).to(dtype)``

The transformer consumes ``timestep/1000`` (sigma) — the sinusoidal embedding
inside the model rescales by 1000 (QwenTimestepProjEmbeddings scale=1000).
"""

from __future__ import annotations

import math

import numpy as np
import torch

# Qwen-Image scheduler_config.json values (Qwen/Qwen-Image, scheduler/)
DEFAULT_NUM_TRAIN_TIMESTEPS = 1000
DEFAULT_SHIFT_TERMINAL = 0.02
DEFAULT_BASE_IMAGE_SEQ_LEN = 256
DEFAULT_MAX_IMAGE_SEQ_LEN = 8192
DEFAULT_BASE_SHIFT = 0.5
DEFAULT_MAX_SHIFT = 0.9


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = DEFAULT_BASE_IMAGE_SEQ_LEN,
    max_seq_len: int = DEFAULT_MAX_IMAGE_SEQ_LEN,
    base_shift: float = DEFAULT_BASE_SHIFT,
    max_shift: float = DEFAULT_MAX_SHIFT,
) -> float:
    """Resolution-dependent mu (diffusers pipeline calculate_shift)."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class FlowMatchEulerSchedule:
    """Stateless-ish flow-match Euler schedule for Qwen-Image (image path).

    Usage::

        sched = FlowMatchEulerSchedule()
        timesteps, sigmas = sched.set_timesteps(num_inference_steps=50, image_seq_len=4096)
        for i in range(num_inference_steps):
            model_output = transformer(...)
            latents = sched.step(model_output, latents, sigmas[i], sigmas[i + 1])
    """

    def __init__(
        self,
        num_train_timesteps: int = DEFAULT_NUM_TRAIN_TIMESTEPS,
        shift_terminal: float | None = DEFAULT_SHIFT_TERMINAL,
        base_image_seq_len: int = DEFAULT_BASE_IMAGE_SEQ_LEN,
        max_image_seq_len: int = DEFAULT_MAX_IMAGE_SEQ_LEN,
        base_shift: float = DEFAULT_BASE_SHIFT,
        max_shift: float = DEFAULT_MAX_SHIFT,
        shift: float = 1.0,
    ) -> None:
        self.num_train_timesteps = num_train_timesteps
        self.shift_terminal = shift_terminal
        self.base_image_seq_len = base_image_seq_len
        self.max_image_seq_len = max_image_seq_len
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.shift = shift

    @classmethod
    def from_config_dict(cls, config: dict) -> "FlowMatchEulerSchedule":
        """Build from a HF scheduler_config.json dict (Qwen-Image / 2.1 keys)."""
        return cls(
            num_train_timesteps=config.get("num_train_timesteps", DEFAULT_NUM_TRAIN_TIMESTEPS),
            shift_terminal=config.get("shift_terminal", DEFAULT_SHIFT_TERMINAL) or None,
            base_image_seq_len=config.get("base_image_seq_len", DEFAULT_BASE_IMAGE_SEQ_LEN),
            max_image_seq_len=config.get("max_image_seq_len", DEFAULT_MAX_IMAGE_SEQ_LEN),
            base_shift=config.get("base_shift", DEFAULT_BASE_SHIFT),
            max_shift=config.get("max_shift", DEFAULT_MAX_SHIFT),
            shift=config.get("shift", 1.0),
        )

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        image_seq_len: int | None = None,
        device: torch.device | str | None = None,
        sigmas: list[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (timesteps (steps,) float32, sigmas (steps+1,) float32, terminal 0 appended).

        Two paths, mirroring diffusers set_timesteps:

        - ``sigmas=None`` (base Qwen-Image / 2.1): pipeline linspace
          ``linspace(1, 1/steps, steps)`` -> dynamic-mu exponential shift ->
          terminal stretch (use_dynamic_shifting=True config).
        - ``sigmas=[...]`` (2.1-Turbo sample_sigmas): explicit grid, static
          ``shift`` transform only (identity at shift=1.0), no dynamic mu.

        Terminal stretch applies on both paths when ``shift_terminal`` is set
        (base 2.1: 0.02; Turbo: None).
        """
        if sigmas is not None:
            # explicit grid: static shift only (diffusers step 2, non-dynamic branch)
            s = np.array(sigmas, dtype=np.float32)
            if self.shift != 1.0:
                s = self.shift * s / (1 + (self.shift - 1) * s)
        else:
            assert num_inference_steps is not None and image_seq_len is not None, (
                "num_inference_steps and image_seq_len are required without explicit sigmas"
            )
            # 1. default sigmas (pipeline computes linspace; float32 as in set_timesteps)
            s = np.linspace(1.0, 1.0 / num_inference_steps, num_inference_steps).astype(np.float32)

            # 2. dynamic mu -> exponential time shift (sigma=1.0 in _time_shift_exponential)
            mu = calculate_shift(
                image_seq_len,
                self.base_image_seq_len,
                self.max_image_seq_len,
                self.base_shift,
                self.max_shift,
            )
            exp_mu = math.exp(mu)
            s = exp_mu / (exp_mu + (1 / s - 1))

        # 3. stretch to terminate at shift_terminal
        if self.shift_terminal:
            one_minus_z = 1 - s
            scale_factor = one_minus_z[-1] / (1 - self.shift_terminal)
            s = 1 - (one_minus_z / scale_factor)

        # 4. tensors (float32, on device), timesteps before appending terminal 0
        sigmas_t = torch.from_numpy(s).to(dtype=torch.float32, device=device)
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
        """One Euler step (diffusers step(), stochastic_sampling=False path).

        fp32 upcast for the update, cast back to model_output dtype.
        """
        sample = sample.to(torch.float32)
        dt = sigma_next - sigma
        prev_sample = sample + dt * model_output
        return prev_sample.to(model_output.dtype)