#!/usr/bin/env bash
# Serve a GGUF on an OpenAI-compatible endpoint for every benchmark.
# Usage: scripts/serve.sh <model.gguf> [port] [ctx_per_slot] [slots]
#
# Runs the official llama.cpp CUDA image under podman: the host's Fedora
# llama.cpp package is a ROCm build that lands on the AMD iGPU, and there is
# no host CUDA toolkit to build against. Prompt caching is on, so the
# ~10k-token spec prefix is computed once per slot.
set -euo pipefail
MODEL="$(readlink -f "$1")"; PORT="${2:-8090}"; CTX="${3:-16384}"; SLOTS="${4:-4}"
IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
podman rm -f llm-serve >/dev/null 2>&1 || true
exec podman run --rm --name llm-serve --device nvidia.com/gpu=all \
  -p "127.0.0.1:${PORT}:8080" -v "$(dirname "$MODEL"):/models:ro,Z" \
  "$IMAGE" -m "/models/$(basename "$MODEL")" --host 0.0.0.0 --port 8080 \
  -ngl 99 -c $((CTX * SLOTS)) -np "$SLOTS" -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --alias model --no-webui --metrics
