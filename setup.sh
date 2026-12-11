#!/bin/sh
# Darlun guided setup — bootstrap entry point (DESIGN.md §6.5).
#
#   ./setup.sh                 # guided: scan -> GPU -> quant -> download -> launch
#   ./setup.sh --check         # hardware + catalog report only
#   ./setup.sh --yes           # accept recommendations, no prompts
#
# Bootstrap: finds a Python >= 3.10, creates a venv, installs the runtime
# deps + torch (CUDA by default; override DARLUN_TORCH_INDEX for CPU / a specific
# cu version), then hands off to darlun_setup.py for the guided flow.
#
#   DARLUN_TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./setup.sh   # CUDA 12.6
#   DARLUN_TORCH_INDEX=https://download.pytorch.org/whl/cpu   ./setup.sh   # CPU-only
#
# Idempotent: the venv and installs are skipped when already present; later
# runs go straight to the guided flow (which resumes downloads and re-launches).

set -eu

REPO_DIR=$(cd "$(dirname "$0")" && pwd)
VENV="$REPO_DIR/.venv"
TORCH_INDEX="${DARLUN_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

PY=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
    echo "darlun setup: no python3 found (need >= 3.10)" >&2
    exit 1
fi

# python version gate (>= 3.10)
"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"python {sys.version.split()[0]} < 3.10")
EOF

if [ ! -x "$VENV/bin/python" ]; then
    echo "darlun setup: creating venv at $VENV"
    "$PY" -m venv "$VENV"
fi

echo "darlun setup: installing dependencies (torch index: $TORCH_INDEX)"
"$VENV/bin/python" -m pip install --quiet --upgrade pip

# torch + torchvision from the chosen index if missing, or if torch is present
# but wrong for the index (e.g. a stale CPU build while the index is CUDA) —
# presence isn't enough; it has to match the intended backend. The check runs
# INSIDE `if` so its non-zero exit isn't fatal under `set -e`.
if "$VENV/bin/python" - "$TORCH_INDEX" <<'EOF'
import sys
from importlib.util import find_spec
index = sys.argv[1]
have = find_spec("torch") is not None and find_spec("torchvision") is not None
if have and "cpu" not in index:
    import torch
    have = torch.cuda.is_available()
sys.exit(0 if have else 1)
EOF
then
    :  # torch is present and matches the index
else
    "$VENV/bin/python" -m pip install --quiet torch torchvision --index-url "$TORCH_INDEX"
fi

# everything else comes from the package's own dependency metadata — no
# hand-maintained list to drift out of sync
"$VENV/bin/python" -m pip install --quiet -e "$REPO_DIR[server]"

exec "$VENV/bin/python" "$REPO_DIR/darlun_setup.py" "$@"
