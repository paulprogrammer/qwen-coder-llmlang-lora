#!/usr/bin/env bash
# Serve a mixture-of-experts GGUF that does not fit in 8 GB of VRAM. Expert weights
# stay in system RAM and everything else goes on the GPU.
# Usage: scripts/serve_moe.sh <model.gguf> [adapter.gguf]
# Thinking is off, matching the training format. The adapter is applied at load
# time, so no merged copy of the model is needed.
set -euo pipefail
MODEL="$(readlink -f "$1")"; LORA="${2:-}"; PORT="${PORT:-8090}"; SLOTS="${SLOTS:-2}"; CTX="${CTX:-16384}"
IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
ARGS=()
MOUNTS=(-v "$(dirname "$MODEL"):/models:ro,z")
if [ -n "$LORA" ]; then
  LORA="$(readlink -f "$LORA")"
  MOUNTS+=(-v "$(dirname "$LORA"):/lora:ro,z"); ARGS+=(--lora "/lora/$(basename "$LORA")")
fi
podman rm -f llm-serve >/dev/null 2>&1 || true
exec podman run --rm --name llm-serve --device nvidia.com/gpu=all \
  -p "127.0.0.1:${PORT}:8080" "${MOUNTS[@]}" \
  "$IMAGE" -m "/models/$(basename "$MODEL")" --host 0.0.0.0 --port 8080 \
  -ngl 99 --cpu-moe -c $((CTX * SLOTS)) -np "$SLOTS" -fa on -t 8 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --alias model --no-webui --metrics "${ARGS[@]}"
