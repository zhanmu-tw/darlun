"""SDXL pipeline module — lean import surface + pure helpers (no weights)."""

import subprocess
import sys

import pytest

from darlun.engine.models.sdxl import pipeline as sdxl


def test_module_import_pulls_no_diffusers_or_transformers():
    """CLI lean-startup discipline: the pipeline module imports torch only;
    diffusers/transformers load inside __init__ (first real run)."""
    code = ("import sys; import darlun.engine.models.sdxl.pipeline; "
            "bad = [m for m in ('diffusers', 'transformers') if m in sys.modules]; "
            "assert not bad, f'pulled {bad} at import'; print('lean')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "lean" in out.stdout


def test_latent_shape():
    assert sdxl.latent_shape(1024, 1024) == (1, 4, 128, 128)
    assert sdxl.latent_shape(768, 1344) == (1, 4, 168, 96)    # (h/8, w/8) order


def test_time_ids_is_sdxl_condensation():
    # original_size + crops_coords_top_left + target_size (diffusers SDXL)
    assert sdxl.time_ids(1024, 768) == [768, 1024, 0, 0, 768, 1024]


def test_class_attributes():
    cls = sdxl.SdxlLightningPipeline
    assert cls.name == "sdxl-lightning"
    assert cls.steps_default == 4
    assert cls.max_steps == 8


def test_satisfies_pipeline_protocol():
    from darlun.engine.pipeline import Pipeline
    # runtime_checkable protocol: structural check on an instance-less class
    # via the methods the protocol requires
    for m in ("encode", "denoise", "decode"):
        assert hasattr(sdxl.SdxlLightningPipeline, m)


# SDXL base scheduler config (stabilityai/stable-diffusion-xl-base-1.0,
# scheduler/scheduler_config.json — verified 2026-12-14)
_SCHED_CFG = {
    "_class_name": "EulerDiscreteScheduler", "_diffusers_version": "0.19.0.dev0",
    "beta_end": 0.012, "beta_schedule": "scaled_linear", "beta_start": 0.00085,
    "clip_sample": False, "interpolation_type": "linear", "num_train_timesteps": 1000,
    "prediction_type": "epsilon", "sample_max_value": 1.0, "set_alpha_to_one": False,
    "skip_prk_steps": True, "steps_offset": 1, "timestep_spacing": "leading",
    "trained_betas": None, "use_karras_sigmas": False,
}


def test_trailing_schedule_is_the_lightning_distillation():
    """ByteDance's recipe: timestep_spacing='trailing' turns the 4-step
    timesteps into exactly [999, 749, 499, 249]. The base config's default
    'leading' gives [751, 501, 251, 1] — wrong timesteps for the distilled
    checkpoint. This is the contract the pipeline's scheduler construction
    must honor."""
    pytest.importorskip("diffusers")
    from diffusers import EulerDiscreteScheduler

    s = EulerDiscreteScheduler.from_config(dict(_SCHED_CFG), timestep_spacing="trailing")
    s.set_timesteps(4)
    assert s.timesteps.tolist() == [999.0, 749.0, 499.0, 249.0]

    lead = EulerDiscreteScheduler.from_config(dict(_SCHED_CFG))
    lead.set_timesteps(4)
    assert lead.timesteps.tolist() != [999.0, 749.0, 499.0, 249.0]