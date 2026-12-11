#!/usr/bin/env bash
# M1 runbook — Darlun on owl (or any Linux box with an NVIDIA GPU).
#
# Usage:  bash scripts/m1_owl.sh <step>
#   setup     venv + torch(CUDA) + deps + editable install
#   download  fetch Qwen/Qwen-Image weights (~57 GB) into models/Qwen-Image
#   t2        real-weight header/keymap/tokenizer checks (no GPU needed)
#   t3        GPU streaming golden test (bit-exact invariants, saves PNGs)
#   all       setup + download + t2 + t3
#
# Run inside tmux for anything long (download/t3):
#   tmux new -s m1 'bash /opt/darlun/scripts/m1_owl.sh all 2>&1 | tee /opt/darlun/logs/m1-all.log'
#
# Env overrides:
#   REPO        repo root            (default /opt/darlun)
#   DARLUN_MODEL_DIR weights dir         (default $REPO/models/Qwen-Image)
#   DARLUN_RESULTS  T3 PNG output        (default /tmp/darlun_m1_results)
#   DARLUN_M1_STEPS denoise steps for T3 (default 20)
#   TORCH_INDEX pip index for torch  (default https://download.pytorch.org/whl/cu126)
set -euo pipefail

REPO="${REPO:-/opt/darlun}"
DARLUN_MODEL_DIR="${DARLUN_MODEL_DIR:-$REPO/models/Qwen-Image}"
DARLUN_RESULTS="${DARLUN_RESULTS:-/tmp/darlun_m1_results}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
VENV="$REPO/.venv"
LOGS="$REPO/logs"
mkdir -p "$LOGS"

log() { printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$*"; }

step_setup() {
    log "setup: venv"
    if [ ! -x "$VENV/bin/python" ]; then
        python3 -m venv "$VENV"
    fi
    "$VENV/bin/pip" install --upgrade pip --quiet

    log "setup: torch (CUDA) — this is the big download"
    if ! "$VENV/bin/python" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        "$VENV/bin/pip" install torch --index-url "$TORCH_INDEX"
    else
        log "setup: torch already present with CUDA"
    fi

    log "setup: runtime deps + pytest"
    "$VENV/bin/pip" install safetensors tokenizers numpy Pillow pyyaml "transformers>=5.0" "huggingface_hub>=0.26" "pytest>=8.0"

    log "setup: editable install"
    "$VENV/bin/pip" install -e "$REPO" --no-deps

    log "setup: smoke — unit tests (CPU)"
    (cd "$REPO" && "$VENV/bin/python" -m pytest tests/unit -q)
}

step_download() {
    log "download: Qwen/Qwen-Image -> $DARLUN_MODEL_DIR (~57 GB, resumable)"
    "$VENV/bin/python" - <<EOF
from huggingface_hub import snapshot_download
path = snapshot_download(
    "Qwen/Qwen-Image",
    local_dir="$DARLUN_MODEL_DIR",
    allow_patterns=["transformer/*", "text_encoder/*", "vae/*", "tokenizer/*"],
    max_workers=4,
)
print("downloaded to", path)
EOF
    log "download: done"
    du -sh "$DARLUN_MODEL_DIR"
}

step_t2() {
    log "t2: real-weight header checks"
    (cd "$REPO" && DARLUN_MODEL_DIR="$DARLUN_MODEL_DIR" "$VENV/bin/python" -m pytest tests/t2_loading -q -s)
}

step_t3() {
    log "t3: GPU streaming golden (needs ~3.5 GB free VRAM; check nvidia-smi)"
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader || true
    (cd "$REPO" && DARLUN_MODEL_DIR="$DARLUN_MODEL_DIR" DARLUN_RESULTS="$DARLUN_RESULTS" \
        "$VENV/bin/python" -m pytest tests/t3_golden -q -s 2>&1 | tee "$LOGS/m1-t3.log")
    log "t3: PNGs in $DARLUN_RESULTS"
}

case "${1:-all}" in
    setup)    step_setup ;;
    download) step_download ;;
    t2)       step_t2 ;;
    t3)       step_t3 ;;
    all)      step_setup; step_download; step_t2; step_t3 ;;
    *)        echo "unknown step: $1 (setup|download|t2|t3|all)" >&2; exit 2 ;;
esac
log "step '${1:-all}' complete"
