"""Unit: setup logic — hardware scan, catalog, fit-based quant recommendation."""

from __future__ import annotations

import pytest

from darlun.setup import (
    GPU,
    Hardware,
    assess_requirements,
    detect_hardware,
    get_model,
    load_catalog,
    recommend_quant,
)


def test_catalog_loads_and_has_21_entries():
    catalog = load_catalog()
    ids = {m["id"] for m in catalog["models"]}
    assert "qwen-image-2.1" in ids
    assert "qwen-image-2.1-turbo" in ids
    model = get_model(catalog, "qwen-image-2.1")
    assert model["family"] == "qwen_image21"
    # display names carry no quant (the old confusion); ladder is largest->smallest
    assert "(" not in model["display"]
    quants = model["quants"]
    assert quants[0]["gb"] > quants[-1]["gb"]
    assert all("level" in q for q in quants)


def test_recommend_picks_largest_that_fits():
    model = {
        "quants": [
            {"file": "x-Q8_0.gguf", "gb": 7.6, "level": "q8"},
            {"file": "x-Q6_K.gguf", "gb": 6.3, "level": "q6"},
            {"file": "x-Q4_K_M.gguf", "gb": 4.2, "level": "q4"},
            {"file": "x-Q4_K_S.gguf", "gb": 3.9, "level": "q4"},
        ],
        "fit": {"gpu_working_set_gb": {"q4": 2.6, "q6": 3.0, "q8": 3.2, "f16": 4.2}},
    }
    # plenty of RAM + VRAM -> largest (Q8_0, 7.6 GB)
    q, _ = recommend_quant(model, gpu_free_gb=12.0, ram_free_gb=20.0)
    assert q["file"] == "x-Q8_0.gguf"

    # 6 GB free RAM -> Q4_K_M (4.2 fits, 6.3 does not under 0.85 headroom)
    q, _ = recommend_quant(model, gpu_free_gb=12.0, ram_free_gb=6.0)
    assert q["file"] == "x-Q4_K_M.gguf"


def test_quant_fit_report_marks_recommended_and_unfit():
    from darlun.setup import quant_fit_report

    model = {
        "quants": [
            {"file": "x-Q8_0.gguf", "gb": 7.6, "level": "q8"},
            {"file": "x-Q4_K_M.gguf", "gb": 4.2, "level": "q4"},
        ],
        "fit": {"gpu_working_set_gb": {"q8": 3.2, "q4": 2.6}},
    }
    # 6 GB RAM: Q8_0 does not fit, Q4 does -> Q4 recommended, Q8 unfit
    rec, _ = recommend_quant(model, gpu_free_gb=12.0, ram_free_gb=6.0)
    rows = quant_fit_report(model, 12.0, 6.0, recommended=rec)
    by_file = {r["file"]: r for r in rows}
    assert by_file["x-Q8_0.gguf"]["fits"] is False
    assert by_file["x-Q4_K_M.gguf"]["fits"] is True
    assert by_file["x-Q4_K_M.gguf"]["recommended"] is True


def test_recommend_falls_back_to_smallest_when_nothing_fits():
    model = {
        "quants": [
            {"file": "x-Q8_0.gguf", "gb": 7.6, "level": "q8"},
            {"file": "x-Q4_K_S.gguf", "gb": 3.9, "level": "q4"},
        ],
        "fit": {"gpu_working_set_gb": {"q4": 2.6, "q8": 3.2}},
    }
    q, reason = recommend_quant(model, gpu_free_gb=4.0, ram_free_gb=3.0)
    assert q["file"] == "x-Q4_K_S.gguf"  # smallest even though it barely fits
    assert "disk" in reason


def test_detect_hardware_graceful_without_nvidia_smi(monkeypatch):
    # nvidia-smi absent (CPU box / non-NVIDIA) -> empty gpus, no crash
    monkeypatch.setattr("darlun.setup._run", lambda cmd: None)
    hw = detect_hardware()
    assert hw.gpus == []
    assert hw.ram_total_gb >= 0
    assert hw.best_gpu() is None


def test_detect_hardware_parses_gpus(monkeypatch):
    fake = {
        "--query-gpu": "0, NVIDIA RTX 3090, 24576, 4892\n1, NVIDIA RTX 3090, 24576, 4798\n",
        "--query-compute": "427691, 19148 MiB, python\n427691, 19242 MiB, python\n",
    }

    def fake_run(cmd):
        joined = " ".join(cmd)
        if "--query-gpu=" in joined:
            return fake["--query-gpu"]
        if "--query-compute-apps=" in joined:
            return fake["--query-compute"]
        return None

    monkeypatch.setattr("darlun.setup._run", fake_run)
    hw = detect_hardware()
    assert len(hw.gpus) == 2
    assert hw.gpus[0].name == "NVIDIA RTX 3090"
    assert abs(hw.gpus[0].free_gb - 4892 / 1024.0) < 0.1
    assert hw.processes[0]["name"] == "python"
    assert abs(hw.processes[0]["mem_gb"] - 19148 / 1024.0) < 0.1
    assert hw.best_gpu().index == 0  # 4892 > 4798


def test_save_run_script(tmp_path):
    from darlun.setup import save_run_script

    script = save_run_script(
        tmp_path, "qwen-image-2.1", "Qwen-Image 2.1",
        ["/opt/darlun/.venv/bin/python", "-m", "darlun.server",
         "--model-dir", "/opt/darlun/models/qwen-image-2.1", "--port", "8081"],
    )
    assert script.name == "run-qwen-image-2.1.sh"
    assert script.exists()
    content = script.read_text()
    assert "exec /opt/darlun/.venv/bin/python -m darlun.server" in content
    assert "--model-dir /opt/darlun/models/qwen-image-2.1" in content
    assert content.startswith("#!/bin/sh")
    assert script.stat().st_mode & 0o111  # executable bit set


def test_is_model_downloaded(tmp_path):
    from darlun.setup import is_model_downloaded

    model = {"id": "m", "display": "M"}
    quant = {"file": "qwen-image-2.1-Q8_0.gguf", "gb": 7.6}
    target = tmp_path / "m"
    assert is_model_downloaded(model, quant, target) is False

    (target / "transformer").mkdir(parents=True)
    (target / "transformer" / quant["file"]).write_text("x")
    (target / "transformer" / "config.json").write_text("{}")
    (target / "text_encoder").mkdir()
    (target / "text_encoder" / "model.safetensors").write_text("x")
    (target / "vae").mkdir()
    (target / "vae" / "diffusion_pytorch_model.safetensors").write_text("x")
    assert is_model_downloaded(model, quant, target) is True


# --- requirements gate ------------------------------------------------------

MODEL = {  # mirrors the turbo entry: TE 17.5 GB, VAE 0.7, q4 working set 2.6
    "fixed_sizes": {"text_encoder_gb": 17.5, "vae_gb": 0.7},
    "fit": {"gpu_working_set_gb": {"q4": 2.6}, "min_free_vram_gb": 2.0, "min_free_ram_gb": 4.0},
}
QUANT = {"file": "x-Q4_K_M.gguf", "gb": 4.2, "level": "q4"}


def _hw(gpu_free=30.0, ram_free=40.0, disk_free=100.0, gpus=None):
    if gpus is None:
        gpus = [GPU(index=0, name="RTX 3090", total_gb=24.0, free_gb=gpu_free)]
    return Hardware(gpus=gpus, ram_total_gb=64.0, ram_free_gb=ram_free, disk_free_gb=disk_free)


def test_assess_no_gpu_blocks():
    a = assess_requirements(MODEL, QUANT, _hw(gpus=[]), nvme=True)
    assert not a.can_run
    assert any("CUDA" in b for b in a.blockers)


def test_assess_vram_below_working_set_blocks():
    # 1 GB free VRAM < min_free_vram_gb (2.0) -> cannot even load working set
    a = assess_requirements(MODEL, QUANT, _hw(gpu_free=1.0), nvme=True)
    assert not a.can_run
    assert any("free VRAM" in b for b in a.blockers)


def test_assess_vram_streaming_warns_not_blocks():
    # 8 GB free: above the floor but below full-pin (4.2+2=6.2)... this actually
    # fits pin; use 5 GB to be between floor (2) and pin-need (6.2)
    a = assess_requirements(MODEL, QUANT, _hw(gpu_free=5.0), nvme=True)
    assert a.can_run                      # runs (streams) — must NOT block
    assert not a.fast_denoise
    assert any("STREAM" in w for w in a.warnings)


def test_assess_low_ram_warns_not_blocks_slow_encode():
    # 10 GB free RAM: above min(4) but below TE-resident (17.5+2) -> encode slow
    a = assess_requirements(MODEL, QUANT, _hw(ram_free=10.0), nvme=True)
    assert a.can_run                      # runs — encode just streams (~8.5s)
    assert not a.fast_encode
    assert any("resident" in w for w in a.warnings)


def test_assess_ram_below_min_blocks():
    a = assess_requirements(MODEL, QUANT, _hw(ram_free=2.0), nvme=True)
    assert not a.can_run
    assert any("free RAM" in b for b in a.blockers)


def test_assess_disk_too_small_blocks():
    # model needs ~4.2+17.5+0.7 = 22.4 GB
    a = assess_requirements(MODEL, QUANT, _hw(disk_free=10.0), nvme=True)
    assert not a.can_run
    assert any("disk" in b for b in a.blockers)


def test_assess_full_path_clean():
    a = assess_requirements(MODEL, QUANT, _hw(gpu_free=30.0, ram_free=40.0), nvme=True)
    assert a.can_run and a.fast_encode and a.fast_denoise
    assert not a.blockers and not a.warnings


def test_assess_co_tenant_noted():
    hw = _hw()
    hw.processes = [{"pid": 1, "mem_gb": 36.0, "name": "strata"}]
    a = assess_requirements(MODEL, QUANT, hw, nvme=True)
    assert any("co-tenant" in n for n in a.notes)


def test_assess_scores_selected_gpu_not_best():
    # user picks a nearly-full GPU (0.5 GB) while GPU 1 is free; the gate must
    # score the SELECTED device and block, not the free one
    gpus = [GPU(0, "3090", 24.0, 0.5), GPU(1, "3090", 24.0, 23.0)]
    a = assess_requirements(MODEL, QUANT, _hw(gpus=gpus), nvme=True,
                            gpu_free_gb=0.5, gpu_index=0)
    assert not a.can_run
    blocker = next(b for b in a.blockers if "free VRAM" in b)
    assert "GPU 0" in blocker            # names the SELECTED card, not the free one
    assert "GPU 1" not in blocker
    # and the same box scored on GPU 1 runs fine
    assert assess_requirements(MODEL, QUANT, _hw(gpus=gpus), nvme=True,
                               gpu_free_gb=23.0, gpu_index=1).can_run
