"""Unit: our FlowMatchEulerSchedule vs diffusers FlowMatchEulerDiscreteScheduler.

Sigmas/timesteps must be bit-identical for Qwen-Image's scheduler config
across step counts and sequence lengths (the schedule drives every image).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift  # noqa: E402

from qi.engine.models.sampler.flow_match_euler import FlowMatchEulerSchedule  # noqa: E402
from qi.harness.compare import assert_bit_exact  # noqa: E402

# Qwen/Qwen-Image scheduler/scheduler_config.json
SCHED_CFG = dict(
    num_train_timesteps=1000,
    shift=1.0,
    shift_terminal=0.02,
    base_image_seq_len=256,
    max_image_seq_len=8192,
    base_shift=0.5,
    max_shift=0.9,
    use_dynamic_shifting=True,
    time_shift_type="exponential",
    invert_sigmas=False,
    use_karras_sigmas=False,
    use_exponential_sigmas=False,
    use_beta_sigmas=False,
    stochastic_sampling=False,
)


@pytest.mark.parametrize("steps,seq_len", [(4, 16), (8, 64), (20, 4096), (50, 4096)])
def test_schedule_bit_exact(steps: int, seq_len: int):
    ref = FlowMatchEulerDiscreteScheduler.from_config(SCHED_CFG)
    sigmas_in = np.linspace(1.0, 1.0 / steps, steps)
    mu = calculate_shift(
        seq_len,
        ref.config.base_image_seq_len,
        ref.config.max_image_seq_len,
        ref.config.base_shift,
        ref.config.max_shift,
    )
    ref.set_timesteps(sigmas=sigmas_in, mu=mu)

    our_timesteps, our_sigmas = FlowMatchEulerSchedule.from_config_dict(SCHED_CFG).set_timesteps(
        steps, seq_len
    )

    assert our_timesteps.shape == ref.timesteps.shape
    assert our_sigmas.shape == ref.sigmas.shape == (steps + 1,)
    assert_bit_exact(
        {"timesteps": ref.timesteps}, {"timesteps": our_timesteps}, context=f"schedule steps={steps}"
    )
    assert_bit_exact(
        {"sigmas": ref.sigmas}, {"sigmas": our_sigmas}, context=f"sigmas steps={steps} seq={seq_len}"
    )


def test_euler_step_matches_diffusers():
    ref = FlowMatchEulerDiscreteScheduler.from_config(SCHED_CFG)
    sigmas_in = np.linspace(1.0, 1.0 / 8, 8)
    mu = calculate_shift(64, 256, 8192, 0.5, 0.9)
    ref.set_timesteps(sigmas=sigmas_in, mu=mu)

    g = torch.Generator().manual_seed(3)
    sample = torch.randn(1, 4, 64, generator=g)
    model_output = torch.randn(1, 4, 64, generator=g)

    # first step() call finds the index via the timestep value (step_index is None -> init)
    ref_out = ref.step(model_output, ref.timesteps[2], sample, return_dict=False)[0]
    our_out = FlowMatchEulerSchedule.step(
        model_output, sample, ref.sigmas[2], ref.sigmas[3]
    )
    assert_bit_exact({"prev": ref_out}, {"prev": our_out}, context="euler step")