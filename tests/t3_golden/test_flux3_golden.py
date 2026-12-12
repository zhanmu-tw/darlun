"""T3 golden: FLUX.3 Image Klein bit-exactness on real weights + GPU (KLEIN-PLAN.md §7).

Requires CUDA + the downloaded gated checkpoint (``DARLUN_FLUX3_DIR``) + the
pinned diffusers ``main`` commit (``Flux3Transformer2DModel``/``AutoencoderKLFlux2``
must be importable — 0.43 predates FLUX.3). Skipped otherwise, so the suite stays
green on dev boxes.

Invariants (same seed — placement/precision must not move numerics):
1. Transformer vs diffusers ``Flux3Transformer2DModel``: bit-exact (bf16,
   QK-norms kept fp32 per diffusers ``_keep_in_fp32_modules``).
2. VAE vs diffusers ``AutoencoderKLFlux2``: bit-exact encode + decode (fp32).
3. Streaming transformer == resident transformer (bit-exact).

Env knobs: ``DARLUN_FLUX3_DIR`` (default /opt/darlun/models/flux-3-image-klein).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", reason="oracle dependency (dev extra)")
if not hasattr(diffusers, "Flux3Transformer2DModel"):
    pytest.skip("Flux3Transformer2DModel requires diffusers main (pinned M0 commit)", allow_module_level=True)

from darlun.engine.models.flux.transformer import Flux3Transformer  # noqa: E402
from darlun.engine.models.vae.flux2_vae import Flux2VAE  # noqa: E402
from darlun.harness.compare import assert_bit_exact  # noqa: E402

MODEL_DIR = Path(os.environ.get("DARLUN_FLUX3_DIR", "/opt/darlun/models/flux-3-image-klein"))
IMG_TOKENS = 32 * 32  # 512px latent grid (small but real weights)
TXT_TOKENS = 80


@pytest.fixture(scope="module")
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA on this box")
    free_mb = torch.cuda.mem_get_info()[0] // (1024 * 1024)
    if free_mb < 12_000:
        pytest.skip(f"only {free_mb} MiB VRAM free; FLUX.3 bf16 transformer needs ~11 GB")
    return torch.device("cuda")


def _transformer_pair(device):
    from diffusers import Flux3Transformer2DModel

    tf_dir = MODEL_DIR / "transformer"
    ref = Flux3Transformer2DModel.from_pretrained(str(tf_dir), torch_dtype=torch.bfloat16).eval().to(device)

    from safetensors.torch import load_file

    cfg = json.loads((tf_dir / "config.json").read_text())
    ours = Flux3Transformer.from_config_dict(cfg)
    sd = {}
    for f in sorted(tf_dir.glob("*.safetensors")):
        sd.update(load_file(str(f)))
    ours.load_state_dict(sd, strict=True)
    ours = ours.to(torch.bfloat16).to(device).eval()
    # diffusers keeps QK-norms fp32 (mirrored by the loader's fp32_key_suffixes)
    for n, p in ours.named_parameters():
        if n.endswith((".norm_q.weight", ".norm_k.weight")):
            p.data = p.data.float()
    return ref, ours


@pytest.mark.t3
def test_transformer_bit_exact_real_weights(cuda):
    if not (MODEL_DIR / "transformer" / "config.json").exists():
        pytest.skip(f"no real weights at {MODEL_DIR} (set DARLUN_FLUX3_DIR)")
    ref, ours = _transformer_pair(cuda)

    g = torch.Generator(device=cuda).manual_seed(0)
    hs = torch.randn(1, IMG_TOKENS, 128, generator=g, device=cuda, dtype=torch.bfloat16)
    ehs = torch.randn(1, TXT_TOKENS, 20480, generator=g, device=cuda, dtype=torch.bfloat16)
    img_ids = (torch.rand(IMG_TOKENS, 4) * 8).float().to(cuda)
    txt_ids = (torch.rand(TXT_TOKENS, 4) * 80).float().to(cuda)
    t = torch.tensor([0.5], device=cuda)
    tt = torch.tensor([0.4], device=cuda)

    with torch.no_grad():
        ref_out = ref(hs, ehs, t, img_ids, txt_ids, target_timestep=tt).sample
        our_out = ours(hs, ehs, t, img_ids, txt_ids, target_timestep=tt)
    assert_bit_exact({"velocity": ref_out}, {"velocity": our_out}, context="T3 FLUX3 transformer (real weights)")


@pytest.mark.t3
def test_vae_bit_exact_real_weights(cuda):
    if not (MODEL_DIR / "vae" / "config.json").exists():
        pytest.skip(f"no real weights at {MODEL_DIR} (set DARLUN_FLUX3_DIR)")
    from diffusers import AutoencoderKLFlux2

    from safetensors.torch import load_file

    vae_dir = MODEL_DIR / "vae"
    ref = AutoencoderKLFlux2.from_pretrained(str(vae_dir), torch_dtype=torch.float32).eval().to(cuda)
    ours = Flux2VAE.from_config_dict(json.loads((vae_dir / "config.json").read_text()))
    ours.load_state_dict(load_file(str(vae_dir / "diffusion_pytorch_model.safetensors")), strict=False)
    ours = ours.float().to(cuda).eval()

    g = torch.Generator(device=cuda).manual_seed(1)
    x = torch.randn(1, 3, 512, 512, generator=g, device=cuda)
    with torch.no_grad():
        ref_z = ref.encode(x).latent_dist.mode()
        our_z = ours.encode(x).mode()
    assert_bit_exact({"latents": ref_z}, {"latents": our_z}, context="T3 FLUX3 VAE encode (real weights)")

    z = torch.randn(1, 32, 64, 64, generator=g, device=cuda)
    with torch.no_grad():
        ref_img = ref.decode(z).sample
        our_img = ours.decode(z)
    assert_bit_exact({"pixels": ref_img}, {"pixels": our_img}, context="T3 FLUX3 VAE decode (real weights)")


@pytest.mark.t3
def test_streaming_equals_resident_real_weights(cuda):
    """The streamer's fp32 QK-norm handling must not change numerics."""
    if not (MODEL_DIR / "transformer" / "config.json").exists():
        pytest.skip(f"no real weights at {MODEL_DIR} (set DARLUN_FLUX3_DIR)")
    import darlun.engine.loader as loader

    resident = loader.load_flux3_transformer(MODEL_DIR, device=cuda, dtype=torch.bfloat16, stream=False)
    streamed = loader.load_flux3_transformer(
        MODEL_DIR, device=cuda, dtype=torch.bfloat16, stream=True, vram_budget_bytes=12 * 2**30
    )

    g = torch.Generator(device=cuda).manual_seed(2)
    hs = torch.randn(1, IMG_TOKENS, 128, generator=g, device=cuda, dtype=torch.bfloat16)
    ehs = torch.randn(1, TXT_TOKENS, 20480, generator=g, device=cuda, dtype=torch.bfloat16)
    img_ids = (torch.rand(IMG_TOKENS, 4) * 8).float().to(cuda)
    txt_ids = (torch.rand(TXT_TOKENS, 4) * 80).float().to(cuda)
    t = torch.tensor([0.5], device=cuda)
    tt = torch.tensor([0.4], device=cuda)

    with torch.no_grad():
        a = resident(hs, ehs, t, img_ids, txt_ids, target_timestep=tt)
        b = streamed(hs, ehs, t, img_ids, txt_ids, target_timestep=tt)
    assert_bit_exact({"resident": a}, {"streamed": b}, context="T3 FLUX3 streaming == resident")
