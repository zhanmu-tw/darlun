#!/bin/sh
# QI Engine guided setup — entry point (DESIGN.md §6.5, Strata pattern).
#
# Status: STUB — lands with M5. Planned flow:
#   1. check: NVIDIA GPU + driver + VRAM, RAM, disk type/space, NVMe, Python >= 3.10
#   2. ask: model (recommended for detected tier), quant, port, bare-metal vs Docker
#   3. install: venv + pinned deps
#   4. download: model files from HF, resumable, shared models/ dir
#   5. launch: write run.sh, start server, print OpenWebUI + MCP config snippets
#
# Idempotent: every step is skipped when already done. Later runs start the server.
# Flags: --check (hardware report only), --yes (recommended answers), --setup (re-ask), --docker
echo "QI Engine setup is not implemented yet (milestone M5)." >&2
echo "See DESIGN.md §6.5 for the planned flow." >&2
exit 1