# Darlun

> Drop-in image generation & editing server for Qwen self-hosters on small GPUs.
> Clone, run one setup script (or one `docker run`), and get an OpenAI-compatible
> endpoint that your agent, OpenWebUI, or MCP client can call to generate and edit
> images. No ComfyUI, no node graphs, no manual model wrangling.

**Status:** pre-alpha. The architecture and roadmap live in [DESIGN.md](DESIGN.md).
**M0 complete** — the full Qwen-Image pipeline (transformer, text encoder, VAE, sampler)
is implemented in our own engine and verified bit-exact against diffusers/transformers
oracles (36 tests). **M1 next**: first pixels on real weights (GPU machine).

## What this will do

- Run the Qwen-Image family (Qwen-Image, Qwen-Image-Edit, Qwen-Image 2.1) on GPUs
  as small as 4 GB VRAM via our own layer-streaming engine — full bf16 quality, or
  Q4 GGUF when you want speed (§5 of the design doc has the memory math)
- Serve an **OpenAI-compatible Images API** (`/v1/images/generations`,
  `/v1/images/edits`) plus async job endpoints for long generations
- Plug into **OpenWebUI** natively (one URL in Settings → Images & Videos) and into
  any **MCP client** (Claude Code, OpenCode, Claude Desktop, …) as image tools
- Guided setup in the Strata pattern: detect your hardware, recommend models that
  fit, resumable downloads, idempotent re-runs, Docker or bare metal

## Quickstart (planned for M5)

```bash
git clone git@git.services.milktea.tw:AgentOps/Darlun.git
cd Darlun
./setup.sh          # first run: guided; later runs: straight to the server
```

…or:

```bash
docker compose up   # once the Dockerfile lands (M5)
```

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[oracle,dev]"
pytest -m t1        # synthetic architecture oracle tests — run on CPU, no GPU needed
```

The `oracle` extra (diffusers/transformers) is **dev/test-only** — the serving path
never imports it. See DESIGN.md §4.5 for the correctness strategy: streaming output
must be bit-identical to full-resident output, verified against a diffusers oracle.

## Repository layout

See DESIGN.md §7. Short version: `src/darlun/engine/` is the streaming engine
(models, runtime scheduler, io/seekers), `src/darlun/server/` the API, `src/darlun/mcp/`
the MCP server, `catalog/` the curated model list, `tests/` the three-tier
correctness harness.

## License

MIT — see [LICENSE](LICENSE). Model weights remain under their upstream licenses;
each catalog entry records its own.