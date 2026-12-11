#!/bin/sh
# QI Engine guided setup — bootstrap entry point (DESIGN.md §6.5).
#
#   ./setup.sh                 # guided: scan -> GPU -> quant -> download -> launch
#   ./setup.sh --check         # hardware + catalog report only
#   ./setup.sh --yes           # accept recommendations, no prompts
#
# Bootstrap: finds a Python >= 3.10, creates a venv, installs the runtime
# deps + torch (CUDA by default; override QI_TORCH_INDEX for CPU / a specific
# cu version), then hands off to qi_setup.py for the guided flow.
#
#   QI_TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./setup.sh   # CUDA 12.6
#   QI_TORCH_INDEX=https://download.pytorch.org/whl/cpu   ./setup.sh   # CPU-only
#
# Idempotent: the venv and installs are skipped when already present; later
# runs go straight to the guided flow (which resumes downloads and re-launches).

set -eu

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
VENV="$REPO_DIR/.venv"
TORCH_INDEX="${QI_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

PY=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
    echo "qi setup: no python3 found (need >= 3.10)" >&2
    exit 1
fi

# python version gate (>= 3.10)
"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"python {sys.version.split()[0]} < 3.10")
EOF

if [ ! -x "$VENV/bin/python" ]; then
    echo "qi setup: creating venv at $VENV"
    "$PY" -m venv "$VENV"
fi

echo "qi setup: installing dependencies (torch index: $TORCH_INDEX)"
"$VENV/bin/python" -m pip install --quiet --upgrade pip

# torch first, from the chosen index, so it isn't pulled as a CPU wheel
if ! "$VENV/bin/python" -c "import torch" 2>/dev/null; then
    "$VENV/bin/python" -m pip install --quiet torch --index-url "$TORCH_INDEX"
fi
# torchvision matches torch (needed by Qwen3VLProcessor's video sub-processor,
# which AutoProcessor resolves even for text-only generation)
if ! "$VENV/bin/python" -c "import torchvision" 2>/dev/null; then
    "$VENV/bin/python" -m pip install --quiet torchvision --index-url "$TORCH_INDEX"
fi

# the runtime deps + server (editable repo install covers pyyaml/hf_hub/etc.)
"$VENV/bin/python" -m pip install --quiet -e "$REPO_DIR[server]" --no-deps
"$VENV/bin/python" -m pip install --quiet safetensors tokenizers numpy Pillow pyyaml \
    "transformers>=5.0" "huggingface_hub>=0.26" fastapi uvicorn

exec "$VENV/bin/python" "$REPO_DIR/qi_setup.py" "$@"
