# DARLUN — single-GPU text-to-image engine (sub-3s, zero host-RAM tolerance).
#
# Base: CUDA 12.6 *runtime* on Ubuntu 22.04 (RTX 3090 = sm_86). The torch
# cu126 wheel bundles its own CUDA libs (cudart/cublas/cudnn), so -runtime is
# enough — no -devel, no system CUDA toolkit. The host NVIDIA driver is
# injected by nvidia-container-toolkit at `docker run --gpus ...`.
#
# Weights are NOT baked in: they live on the /models volume and download on
# first boot (see docker/entrypoint.sh). Keeps the image model-agnostic.
FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

# python3.10 (jammy stock; torch 2.14.1+cu126 has a cp310 wheel) + pip + git.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install torch (pinned to owl's validated build) + the engine in ONE resolve
# so pip can't swap the cu126 torch for a PyPI build. --extra-index-url lets
# pip find torch==2.14.1+cu126 on the cu126 index and everything else on PyPI.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip setuptools wheel && \
    pip install --no-cache-dir \
        "torch==2.14.1+cu126" ".[server]" \
        --extra-index-url https://download.pytorch.org/whl/cu126

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# weights + metrics volume (HF cache lands under /models/hf)
VOLUME ["/models"]
EXPOSE 8080

# Server health. start-period is generous: a cold first boot downloads ~6.6GB
# of weights before the server binds (set HF_TOKEN for a faster pull).
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
    CMD python3 -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=4).status==200 else 1)"

ENTRYPOINT ["/entrypoint.sh"]