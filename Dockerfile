# QI Engine container (DESIGN.md §6.6).
#
# Status: STUB — lands with M5. Plan:
#   - slim CUDA runtime base (no dev extras in the image)
#   - pinned deps installed from pyproject (no oracle extra)
#   - server code copied in; models on a named volume (first-run download or pre-mounted)
#   - non-root user; optional QI_API_KEY env
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
RUN echo "QI Engine Dockerfile is a stub (milestone M5) — see DESIGN.md §6.6"