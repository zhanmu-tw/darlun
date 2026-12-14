#!/usr/bin/env bash
# DARLUN container entrypoint: config from DARLUN_* env (qengine-style),
# weights warmed at boot, then serve.
#
#   DARLUN_MODEL      engine model            (default: sdxl-lightning)
#   DARLUN_VARIANT    weight variant          (default: catalog first)
#   DARLUN_HOST       bind host               (default: 0.0.0.0)
#   DARLUN_PORT       bind port               (default: 8080)
#   DARLUN_CACHE_DIR  weights cache root      (default: /models/hf)
#   DARLUN_METRICS    JSONL metrics path      (default: /models/darlun-metrics.jsonl)
#   DARLUN_VERIFY     sha256-verify downloads (default: 1; 0/false/no disables)
#   HF_TOKEN          optional: faster pulls + gated repos (empty → ignored)
set -euo pipefail

MODEL="${DARLUN_MODEL:-sdxl-lightning}"
VARIANT="${DARLUN_VARIANT:-}"
HOST="${DARLUN_HOST:-0.0.0.0}"
PORT="${DARLUN_PORT:-8080}"
CACHE_DIR="${DARLUN_CACHE_DIR:-/models/hf}"
METRICS="${DARLUN_METRICS:-/models/darlun-metrics.jsonl}"
VERIFY="${DARLUN_VERIFY:-1}"

# compose interpolation yields HF_TOKEN="" when unset — an empty token is not
# the same as no token to the hub client, so drop it rather than pass "".
[ -n "${HF_TOKEN:-}" ] || unset HF_TOKEN

export HF_HOME="$CACHE_DIR"
mkdir -p "$CACHE_DIR" "$(dirname "$METRICS")"

echo "[darlun] model=${MODEL} variant=${VARIANT:-<catalog default>} host=${HOST} port=${PORT} verify=${VERIFY}"
echo "[darlun] cache=${CACHE_DIR} token=$([ -n "${HF_TOKEN:-}" ] && echo set || echo unset)"

# Boot-time download warm-up: the engine fetches weights on init anyway, but
# doing it here surfaces stalls/failures in `docker logs` at boot instead of a
# 503 on the first request. download_model is idempotent — cached files are
# skipped, so restarts are instant.
python3 - "$MODEL" "$VARIANT" "$VERIFY" <<'PY'
import os, sys
from darlun.catalog import load_catalog
from darlun.engine.download import download_model

model, variant = sys.argv[1], (sys.argv[2] or None)
verify = sys.argv[3].lower() not in ("", "0", "false", "no")
entry = load_catalog()["models"][model]
paths = download_model(entry, variant=variant, verify=verify)
print(f"[darlun] weights ready: {len(paths)} files (cache: {os.environ['HF_HOME']})",
      flush=True)
PY

echo "[darlun] serving on ${HOST}:${PORT}"
exec darlun serve --model "$MODEL" ${VARIANT:+--variant "$VARIANT"} \
     --host "$HOST" --port "$PORT" --metrics "$METRICS"