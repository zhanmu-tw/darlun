# Hardware Guide

Status: stub — full content lands with M5 (DESIGN.md §2 and §5.3 are the spec).

## Target hardware

- **Primary:** NVIDIA ≤8 GB VRAM (RTX 3050/3060/4060 class), 16–32 GB system RAM, NVMe SSD
- **Secondary:** 12–24 GB cards (bf16 paths practical), Docker-first setups

## What matters, in order

1. **VRAM** — sets how many transformer blocks can be pinned; streaming covers the rest
2. **System RAM** — the streaming cache lives here; Q4 (~12 GB) fits 16–32 GB and is 3–6×
   faster than streaming from NVMe
3. **NVMe** — required for acceptable bf16/disk-streaming speeds; the setup script warns
   on non-NVMe
4. **Driver** — recent NVIDIA driver + CUDA 12.x

## Expected performance (targets, DESIGN.md §5.3)

| Hardware | Model | Target |
| -------- | ----- | ------ |
| 8 GB VRAM + 32 GB RAM + NVMe | Qwen-Image, Q4_K_M, 10 steps | ≤ 5 min/image |
| same | Qwen-Image, bf16, 10 steps (RAM-cached) | ≤ 8 min/image |
| 8 GB + 16 GB RAM | Qwen-Image, Q4_K_M, 10 steps | ≤ 8 min/image |