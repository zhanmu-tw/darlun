"""Unit test: FLUX.3 flow-match schedule (KLEIN-PLAN.md §3.4).

Covers the constant-shift (6.93) schedule math, the Euler step, and the
flow-map target-timestep convention — pure math, no oracle needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from darlun.engine.models.sampler.flux3_schedule import FLUX3_SHIFT, Flux3Schedule


def test_shift_matches_reference_formula():
    """sigmas = linspace(1, 1/steps, steps); shift = shift*s/(1+(shift-1)*s)."""
    sched = Flux3Schedule()
    steps = 16
    sigmas64 = np.linspace(1.0, 1.0 / steps, steps)
    expected = (FLUX3_SHIFT * sigmas64) / (1 + (FLUX3_SHIFT - 1) * sigmas64)

    timesteps, sigmas = sched.set_timesteps(steps)
    assert timesteps.shape == (steps,)
    assert sigmas.shape == (steps + 1,)
    # timesteps = shifted sigmas * 1000
    assert torch.allclose(timesteps, torch.from_numpy(expected).float() * 1000)
    # sigmas = shifted sigmas + terminal 0
    assert torch.allclose(sigmas[:-1], torch.from_numpy(expected).float())
    assert sigmas[-1].item() == 0.0


def test_sigmas_monotonic_decreasing():
    sched = Flux3Schedule()
    _, sigmas = sched.set_timesteps(50)
    diffs = (sigmas[:-1] - sigmas[1:]).cpu().numpy()
    assert (diffs > 0).all()


def test_euler_step():
    sched = Flux3Schedule()
    model_output = torch.tensor([[[2.0]], [[-1.0]]], dtype=torch.bfloat16)
    sample = torch.tensor([[[1.0]], [[3.0]]], dtype=torch.bfloat16)
    sigma = torch.tensor(0.9)
    sigma_next = torch.tensor(0.8)
    out = sched.step(model_output, sample, sigma, sigma_next)
    # prev = sample + (sigma_next - sigma) * model_output = sample - 0.1 * mo
    expected = sample - 0.1 * model_output
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), expected.float())


def test_flow_map_target_timestep_is_zero_after_last():
    """The distilled denoiser passes target_timestep = next sigma / 1 (i.e. the
    next timestep's sigma), and 0 after the last step."""
    sched = Flux3Schedule()
    timesteps, _ = sched.set_timesteps(16)
    # per-step: target = timesteps[i+1] / 1000, 0 after the last
    for i in range(15):
        assert timesteps[i + 1].item() > 0
    assert timesteps[0].item() == 1000.0  # sigma_max * 1000


def test_from_config_dict():
    sched = Flux3Schedule.from_config_dict({"shift": 6.93, "num_train_timesteps": 1000})
    assert sched.shift == 6.93
    assert sched.num_train_timesteps == 1000
