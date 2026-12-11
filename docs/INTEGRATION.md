# Integration Guide

Status: stub — full content lands with M5 (DESIGN.md §6.4 is the spec).

## Path A — OpenWebUI native image generation (zero-friction default)

1. OpenWebUI → **Settings → Images & Videos** (admin) → add connection
2. Connection Type: **OpenAI compatible**
3. API base URL: `http://<your-box>:<port>/v1`
4. Ensure the instance has `ENABLE_IMAGE_GENERATION=1`
5. Pick the QI Engine model (discovered via `/v1/models`) and generate

The chat LLM is not involved — OpenWebUI calls `/v1/images/generations` directly.

## Path B — MCP tools (agentic)

Register the QI Engine MCP server with your client (Claude Code, OpenCode,
OpenWebUI tools). The LLM decides to call `generate_image` / `edit_image`;
images come back as MCP image content blocks.

Requires the user's LLM to have reliable native tool-calling (documented caveat).

## Any OpenAI SDK

```bash
curl http://localhost:8080/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a fox in the snow", "model": "qwen-image-q4", "size": "1024x1024"}'
```

(Endpoint shapes per DESIGN.md §6.2 — async jobs via `/v1/images/jobs` for
long generations.)