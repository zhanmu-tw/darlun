"""Guided setup logic (DESIGN.md §6.5) — hardware scan, fit-based quant
recommendation, resumable model download.

Pure logic lives in free functions (testable without a GPU); the interactive
flow in darlun_setup.py drives these. Recommendations are honest: they use
*measured* free VRAM/RAM at runtime (co-tenant aware — strata on a shared box,
for example), with a headroom factor.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# headroom factor: we recommend only if the working set fits within this
# fraction of the measured free memory (strata-style co-tenancy needs slack)
HEADROOM = 0.85


@dataclass
class GPU:
    index: int
    name: str
    total_gb: float
    free_gb: float

    def describe(self) -> str:
        return f"GPU {self.index}: {self.name}  {self.total_gb:.0f} GB total · {self.free_gb:.1f} GB free"


@dataclass
class Hardware:
    gpus: list[GPU]
    processes: list[dict] = field(default_factory=list)  # flat {pid, mem_gb, name}
    ram_total_gb: float = 0.0
    ram_free_gb: float = 0.0
    disk_free_gb: float = 0.0
    cpu_cores: int = 0
    cpu_threads: int = 0
    cpu_percent: float = 0.0

    def best_gpu(self) -> GPU | None:
        if not self.gpus:
            return None
        return max(self.gpus, key=lambda g: g.free_gb)


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return out.stdout if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


_cpu_prev: dict[str, int] | None = None


def _cpu_topology() -> tuple[int, int]:
    """(physical cores, logical threads) read from /proc/cpuinfo."""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        threads = sum(1 for ln in lines if ln.startswith("processor"))
        core_ids = {ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("core id")}
        cores = len(core_ids) or threads
        return cores, threads
    except OSError:
        return 0, 0


def _cpu_percent() -> float:
    """CPU utilisation since the previous call (0.0 on the first call)."""
    global _cpu_prev
    try:
        parts = Path("/proc/stat").read_text().splitlines()[0].split()
        if parts[0] != "cpu":
            return 0.0
        vals = list(map(int, parts[1:8]))  # user nice system idle iowait irq softirq steal
    except (OSError, ValueError, IndexError):
        return 0.0
    cur = {"total": sum(vals), "idle": vals[3] + vals[4]}  # idle + iowait
    if _cpu_prev is None:
        _cpu_prev = cur
        return 0.0
    d_total = cur["total"] - _cpu_prev["total"]
    d_idle = cur["idle"] - _cpu_prev["idle"]
    _cpu_prev = cur
    if d_total <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total)))


def detect_hardware(models_dir: Path | None = None) -> Hardware:
    """Scan GPUs (nvidia-smi), RAM (/proc/meminfo), and disk (models dir or /)."""
    gpus: list[GPU] = []
    gpu_out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits"])
    # flat process list (compute apps have no per-GPU column without gpu_uuid)
    processes: list[dict] = []
    procs_out = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name",
                      "--format=csv,noheader,nounits"])
    if procs_out:
        for line in procs_out.strip().splitlines():
            parts = [p.strip() for p in line.split(",", 2)]
            if len(parts) == 3 and parts[0].isdigit():
                processes.append({
                    "pid": int(parts[0]),
                    "mem_gb": float(parts[1].split()[0]) / 1024.0,
                    "name": parts[2],
                })

    if gpu_out:
        for line in gpu_out.strip().splitlines():
            idx, name, total, free = [p.strip() for p in line.split(",")]
            gpus.append(GPU(
                index=int(idx), name=name,
                total_gb=float(total) / 1024.0, free_gb=float(free) / 1024.0,
            ))

    ram_total = ram_free = 0.0
    try:
        mem = Path("/proc/meminfo").read_text()
        vals = {}
        for line in mem.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                vals[k] = int(v.strip().split()[0])  # kB
        ram_total = vals.get("MemTotal", 0) / 1e6
        ram_free = vals.get("MemAvailable", 0) / 1e6
    except OSError:
        pass

    disk_free = 0.0
    try:
        target = models_dir or Path.home()
        if not target.exists():
            target = target.parent
        disk_free = shutil.disk_usage(target).free / 1e9
    except OSError:
        pass

    cores, threads = _cpu_topology()
    return Hardware(gpus=gpus, processes=processes,
                    ram_total_gb=ram_total, ram_free_gb=ram_free, disk_free_gb=disk_free,
                    cpu_cores=cores, cpu_threads=threads, cpu_percent=_cpu_percent())


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------


def load_catalog(path: Path | None = None) -> dict:
    if path is None:
        # __file__ = .../code/src/darlun/setup/__init__.py -> repo root = parents[3]
        path = Path(__file__).resolve().parents[3] / "catalog" / "models.yaml"
    return yaml.safe_load(path.read_text())


def get_model(catalog: dict, model_id: str) -> dict:
    for m in catalog["models"]:
        if m["id"] == model_id:
            return m
    raise KeyError(f"unknown model id: {model_id}")


# ---------------------------------------------------------------------------
# fit-based recommendation
# ---------------------------------------------------------------------------


def _quant_level(quant: dict) -> str:
    return quant.get("level", "q4")


def _quant_fits(quant: dict, model: dict, gpu_free_gb: float, ram_free_gb: float) -> tuple[bool, str]:
    """Whether a quant fits free VRAM+RAM, with a human reason."""
    level = _quant_level(quant)
    ws = model.get("fit", {}).get("gpu_working_set_gb", {}).get(level, 2.6)
    needs_ram = quant["gb"]
    needs_vram = ws
    ram_ok = needs_ram <= ram_free_gb * HEADROOM
    vram_ok = needs_vram <= gpu_free_gb * HEADROOM
    if ram_ok and vram_ok:
        return True, f"✓ fits ({needs_ram:.1f} GB RAM ≤ {ram_free_gb * HEADROOM:.1f}, VRAM ~{needs_vram:.1f} GB)"
    parts = []
    if not ram_ok:
        parts.append(f"needs {needs_ram:.1f} GB RAM (you have {ram_free_gb * HEADROOM:.1f} usable)")
    if not vram_ok:
        parts.append(f"VRAM working set {needs_vram:.1f} GB > {gpu_free_gb * HEADROOM:.1f} usable")
    return False, "✗ " + "; ".join(parts)


def recommend_quant(model: dict, gpu_free_gb: float, ram_free_gb: float) -> tuple[dict | None, str]:
    """Largest quantization that fits measured free VRAM+RAM with headroom.

    RAM tier = packed transformer size (RAM-resident streaming target);
    VRAM = the streaming working set (VAE + one block + activations + ctx).
    The text encoder (17.5 GB bf16) streams once per unique prompt and is NOT
    part of the residency decision — it's a disk/NVMe one-time cost.
    """
    quants = model.get("quants", [])
    if not quants:
        return None, "no quantizations listed for this model"

    fitting: list[tuple[dict, str]] = []
    for q in quants:
        ok, reason = _quant_fits(q, model, gpu_free_gb, ram_free_gb)
        if ok:
            fitting.append((q, reason))
    if not fitting:
        smallest = min(quants, key=lambda q: q["gb"])
        return smallest, (
            f"nothing fits with {HEADROOM:.0%} headroom — smallest ({smallest['gb']:.1f} GB) "
            f"will stream from disk; slower"
        )
    # largest that fits (by size)
    largest = max(fitting, key=lambda x: x[0]["gb"])
    return largest[0], largest[1]


def quant_fit_report(model: dict, gpu_free_gb: float, ram_free_gb: float,
                     recommended: dict | None = None) -> list[dict]:
    """Per-quant fit status for the setup display (largest -> smallest)."""
    rows = []
    for q in model.get("quants", []):
        ok, reason = _quant_fits(q, model, gpu_free_gb, ram_free_gb)
        rows.append({"file": q["file"], "gb": q["gb"], "fits": ok, "reason": reason,
                     "recommended": recommended is not None and q["file"] == recommended["file"]})
    return rows


# ---------------------------------------------------------------------------
# hardware requirements assessment (gate + guidance)
# ---------------------------------------------------------------------------
#
# Anchored to measured floors on the reference box (RTX 3090, Qwen-Image-2.1
# Turbo, 1024px): full-pin denoise 6.3s; transformer streamed (8 GB budget)
# denoise 67s (total 89s); text-encoder-resident encode 3s; streamed encode
# 8.5s (21s when VRAM is *also* tight). Two kinds of requirement:
#   * hard floor  — the model cannot run below it -> BLOCK.
#   * fast path   — runs but far slower -> WARN, allow continue.
# We only block on the hard floor so a small GPU that can still stream is never
# wrongly locked out; everything else is an explicit, measured-speed warning.

# VRAM the transformer pins fully when free_vram >= quant_gb + PIN_SLACK_GB
# (activations + attention ctx beyond the weights). Below that it streams.
PIN_SLACK_GB = 2.0
# free RAM needed to keep the text encoder resident (its size + slack). The
# slack mirrors the seeker's co-tenant warm margin (_WARM_MARGIN_BYTES ≈ 6 GiB):
# the runtime only warms the TE when budget fits available-minus-margin, so a
# 17.5 GB TE needs ~24 GB free to actually stay resident. Below that, encode
# re-streams from disk each prompt. Using a small slack here would let the setup
# promise a 3s encode the box can't deliver.
TE_RESIDENT_SLACK_GB = 6.5


def detect_nvme(path: Path | None = None) -> bool | None:
    """True if the device backing ``path`` is non-rotational (SSD/NVMe).

    Best-effort and fail-open: returns None when it can't tell (treated as
    "don't warn"). Read-only: ``st_dev`` -> ``/sys/dev/block/<M>:<m>/rotational``.
    """
    import os

    try:
        target = path or Path.home()
        while not target.exists():
            target = target.parent
        st = os.stat(target)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        for cand in (f"/sys/dev/block/{major}:{minor}/queue/rotational",
                     f"/sys/dev/block/{major}:{minor}/rotational"):
            p = Path(cand)
            if p.exists():
                return p.read_text().strip() == "0"
    except OSError:
        return None
    return None


@dataclass
class Assessment:
    blockers: list[str]
    warnings: list[str]
    notes: list[str]
    fast_encode: bool   # text encoder can stay resident -> ~3s encode
    fast_denoise: bool  # transformer can stay pinned -> roofline denoise

    @property
    def can_run(self) -> bool:
        return not self.blockers


def assess_requirements(
    model: dict, quant: dict, hw: "Hardware", *, nvme: bool | None = True,
    gpu_free_gb: float | None = None, gpu_index: int | None = None,
) -> Assessment:
    """Gate + guidance for the selected model/quant against measured hardware.

    ``gpu_free_gb``/``gpu_index`` score against a *specific* device (the one
    setup selected); when None, uses the GPU with most free VRAM.
    """
    fit = model.get("fit", {})
    fixed = model.get("fixed_sizes", {})
    te_gb = fixed.get("text_encoder_gb", 17.5)
    vae_gb = fixed.get("vae_gb", 1.4)
    q_gb = quant["gb"]
    ws_gb = fit.get("gpu_working_set_gb", {}).get(_quant_level(quant), 2.6)
    min_vram = fit.get("min_free_vram_gb", 2.0)
    min_ram = fit.get("min_free_ram_gb", 4.0)

    gpu = hw.best_gpu()
    # score against the selected device when one is given, else the freest GPU
    vram = gpu_free_gb if gpu_free_gb is not None else (gpu.free_gb if gpu else 0.0)
    gidx = gpu_index if gpu_index is not None else (gpu.index if gpu else 0)
    ram = hw.ram_free_gb

    blockers: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []

    # --- GPU / VRAM -------------------------------------------------------
    if gpu is None:
        blockers.append(
            "No NVIDIA CUDA GPU detected. Darlun needs a CUDA GPU with bf16 "
            "tensor cores (Ampere/RTX 30-series or newer); CPU inference is not "
            "a supported path for a multi-billion-parameter diffusion model."
        )
    else:
        if vram < min_vram:
            blockers.append(
                f"GPU {gidx} has only {vram:.1f} GB free VRAM — below the "
                f"{min_vram:.1f} GB needed to load even the streaming working set "
                f"(VAE + one block + activations). Free VRAM or pick a smaller quant."
            )
        elif vram < q_gb + PIN_SLACK_GB:
            warnings.append(
                f"{vram:.1f} GB free VRAM < ~{q_gb + PIN_SLACK_GB:.1f} GB to keep the "
                f"transformer fully pinned: it will STREAM between steps. Measured on "
                f"a 3090 this took denoise from ~6s to ~60-70s (image still correct, "
                f"just slow). A 24 GB card avoids this."
            )

    # --- RAM / text-encoder residency (the encode speed dial) -------------
    if ram < min_ram:
        blockers.append(
            f"{ram:.1f} GB free RAM — below the {min_ram:.1f} GB floor to stream the "
            f"text encoder / transformer. Close other workloads or add RAM."
        )
    fast_encode = ram >= te_gb + TE_RESIDENT_SLACK_GB
    if not fast_encode and ram >= min_ram:
        enc_note = "encode ~8.5s from NVMe" if nvme is not False else "encode 30s+ from a spinning/SSD-class disk"
        warnings.append(
            f"{ram:.1f} GB free RAM < ~{te_gb + TE_RESIDENT_SLACK_GB:.0f} GB to keep the "
            f"{te_gb} GB text encoder resident, so it re-streams each prompt: "
            f"{enc_note} instead of ~3s. Fast encode needs ~{te_gb + TE_RESIDENT_SLACK_GB:.0f} GB "
            f"free RAM (on a shared box, reserve it by capping the co-tenant)."
        )
    elif fast_encode:
        notes.append(
            f"Free RAM covers the {te_gb} GB text encoder + headroom: the server "
            f"pre-warms it into the page cache at startup, so even the first image "
            f"encodes in ~3s (reclaimable, so it never harms a co-tenant)."
        )

    # --- disk -------------------------------------------------------------
    need_gb = q_gb + te_gb + vae_gb
    if hw.disk_free_gb and hw.disk_free_gb < need_gb:
        blockers.append(
            f"Only {hw.disk_free_gb:.0f} GB free disk — this model needs ~{need_gb:.0f} GB "
            f"(transformer {q_gb} + text encoder {te_gb} + VAE {vae_gb})."
        )
    if nvme is False and not fast_encode:
        warnings.append(
            "Non-NVMe disk + non-resident text encoder: prompt encoding is disk-bound "
            "and will be very slow. NVMe is strongly recommended."
        )

    # --- co-tenant visibility --------------------------------------------
    if hw.processes:
        tenants = ", ".join(f"{p['name']} ({p['mem_gb']:.1f} GB)" for p in hw.processes[:4])
        notes.append(f"GPU co-tenants detected: {tenants} — recommendations use *free* memory, not total.")

    return Assessment(
        blockers=blockers, warnings=warnings, notes=notes,
        fast_encode=fast_encode,
        fast_denoise=(gpu is not None and vram >= q_gb + PIN_SLACK_GB),
    )


def requirements_summary(a: Assessment) -> str:
    """Multi-line human render of an assessment for the setup display."""
    lines = ["── Requirements ───────────────────────────────────────────"]
    for n in a.notes:
        lines.append(f"  · {n}")
    for w in a.warnings:
        lines.append(f"  ⚠ {w}")
    for b in a.blockers:
        lines.append(f"  ✖ {b}")
    if a.can_run and not a.warnings:
        lines.append("  ✓ hardware meets the fast path for this model")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------


def download_model(
    model: dict,
    quant: dict,
    target: Path,
    *,
    repo: str | None = None,
    text_encoder_repo: str | None = None,
    progress: bool = True,
) -> Path:
    """Fetch transformer GGUF + TE/VAE/processor/scheduler/config into target/.

    Layout matches the loader: ``transformer/<file>.gguf`` + ``config.json``,
    ``text_encoder/``, ``vae/``, ``processor/``, ``scheduler/``,
    ``model_index.json``. Resumable (huggingface_hub snapshots).
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    gguf_repo = repo or model["sources"]["transformer"]
    te_repo = text_encoder_repo or model["sources"]["text_encoder"]

    # 1. transformer GGUF + config.json (config comes from the reference repo's
    #    'transformer/' dir — download it into `target`, not `target/transformer`)
    tf_dir = target / "transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(gguf_repo, quant["file"], local_dir=str(tf_dir))
    try:
        hf_hub_download(te_repo, "transformer/config.json", local_dir=str(target))
    except Exception:
        # tolerate: config may be constructible from GGUF metadata instead
        pass

    # 2. everything else from the model's reference repo
    snapshot_download(
        te_repo,
        local_dir=str(target),
        allow_patterns=[
            "text_encoder/*",
            "vae/*",
            "processor/*",
            "scheduler/*",
            "model_index.json",
        ],
    )

    # 3. persist the resolved choices for reproducibility
    (target / "darlun-selection.json").write_text(json.dumps(
        {"model": model["id"], "quant": quant["file"], "source_repo": gguf_repo}, indent=2
    ))
    return target

def download_flux3(
    model: dict,
    target: Path,
    *,
    token: bool = True,
    progress: bool = True,
) -> Path:
    """Fetch the FLUX.3 checkpoint (single gated repo) into ``target/``.

    The repo ships the classic diffusers layout (``transformer/`` + ``vae/`` +
    ``text_encoder/``, with the tokenizer under ``text_encoder/``) plus the
    single-file modular export and the root configs. ``token=True`` uses the
    cached ``huggingface-cli login`` (the repo is behind the FLUX.3 Kommunity
    License gate — the user must have accepted it on the HF page first).
    """
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    repo = model["sources"]["checkpoint"]
    try:
        snapshot_download(
            repo,
            token=token,
            local_dir=str(target),
            allow_patterns=[
                "transformer/*",
                "vae/*",
                "text_encoder/*",
                "ae.safetensors",
                "config.json",
                "manifest.json",
                "modular_model_index.json",
            ],
        )
    except Exception as exc:
        msg = str(exc)
        if "gated" in msg.lower() or "not in the authorized list" in msg or "401" in msg or "403" in msg:
            raise RuntimeError(
                f"FLUX.3 is gated: accept the FLUX.3 Kommunity License at "
                f"https://huggingface.co/{repo} (then `huggingface-cli login` with a "
                f"token that has access). Underlying error: {msg}"
            ) from exc
        raise

    (target / "darlun-selection.json").write_text(json.dumps(
        {"model": model["id"], "quant": "bf16", "source_repo": repo}, indent=2
    ))
    return target


def save_run_script(repo_root: Path, model_id: str, display: str, cmd: list[str]) -> Path:
    """Persist the exact launch command as ``run-<model-id>.sh`` (Strata pattern)
    so re-launching is ``./run-<model-id>.sh`` instead of re-running setup.

    ``cmd`` is the full argv (program first); args are shell-quoted for safety.
    """
    import shlex

    script = repo_root / f"run-{model_id}.sh"
    script.write_text(
        "#!/bin/sh\n"
        f"# Darlun launch — {display} ({model_id})\n"
        "# generated by darlun_setup.py; re-run ./setup.sh --setup to reconfigure\n"
        f"exec {shlex.join(cmd)}\n"
    )
    script.chmod(0o755)
    return script


def is_model_downloaded(model: dict, quant: dict, target: Path) -> bool:
    """True when the transformer + config + TE/VAE weights are all present.

    ``huggingface_hub`` downloads are resumable, so a missing file just means
    the next download picks up where it left off — this is only a fast-path
    check to avoid re-prompting when everything is already on disk.
    """
    def _has_safetensors(d: Path) -> bool:
        return d.is_dir() and any(d.glob("*.safetensors"))

    if model.get("family") == "flux3":
        # classic diffusers layout: transformer shards (+ index.json), vae/, text_encoder/
        tf = target / "transformer"
        return (
            (tf / "config.json").exists()
            and _has_safetensors(tf)
            and _has_safetensors(target / "vae")
            and _has_safetensors(target / "text_encoder")
        )

    return (
        (target / "transformer" / quant["file"]).exists()
        and (target / "transformer" / "config.json").exists()
        and _has_safetensors(target / "text_encoder")
        and _has_safetensors(target / "vae")
    )
