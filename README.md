# Darlun

Self-hosted Qwen-Image server for small GPUs. One script to install, then an
OpenAI-compatible Images API that your agents, OpenWebUI, or MCP clients can
call — no ComfyUI, no node graphs, no manual model wrangling.

## What it does

- Runs Qwen-Image 2.1 (and the Turbo / Uncensored variants) on GPUs as small as
  4 GB VRAM via our own layer-streaming engine — full bf16, or GGUF quantized.
- Serves an OpenAI-compatible API (`/v1/images/generations`, plus async jobs with
  progress streaming and download).
- Plugs into OpenWebUI (Settings → Images & Videos) and any MCP client.
- Guided setup: detects your hardware, recommends a model that fits, downloads
  it, and writes a `run-*.sh` to relaunch.

## Quickstart

```bash
git clone https://github.com/zhanmu-tw/darlun
cd darlun
./setup.sh
```

Requires Python ≥ 3.10 and an NVIDIA GPU. The setup flow walks the rest.

## License

MIT — see [LICENSE](LICENSE). Model weights remain under their upstream
licenses; each catalog entry records its own.
