#!/usr/bin/env bash
# Serve a mixture-of-experts GGUF that does not fit in 8 GB of VRAM. Expert weights
# stay in system RAM and everything else goes on the GPU.
# Usage: scripts/serve_moe.sh <model.gguf> [adapter.gguf[,adapter.gguf...]]
# Thinking is off, matching the training format. The adapter is applied at load
# time, so no merged copy of the model is needed. A comma-separated list of adapters
# is applied together at equal strength (1/N each), which averages their weights.
# DEVICE=amd serves from the AMD GPU through Vulkan instead of NVIDIA plus CPU.
set -euo pipefail
MODEL="$(readlink -f "$1")"; LORA="${2:-}"; PORT="${PORT:-8090}"; SLOTS="${SLOTS:-2}"; CTX="${CTX:-16384}"
if [ "${DEVICE:-nvidia}" = amd ]; then
  IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-vulkan}"
  GPU=(--device nvidia.com/gpu=all --device /dev/dri --security-opt label=disable); PLACE=(-dev Vulkan1)
else
  IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}"
  GPU=(--device nvidia.com/gpu=all); PLACE=(--cpu-moe)
fi
ARGS=()
MOUNTS=(-v "$(dirname "$MODEL"):/models:ro,z")
if [[ "$LORA" == *,* ]]; then
  IFS=, read -ra ALL <<< "$LORA"; SCALE="$(awk "BEGIN{printf \"%.6f\", 1/${#ALL[@]}}")"; LIST=""
  for i in "${!ALL[@]}"; do
    F="$(readlink -f "${ALL[$i]}")"; MOUNTS+=(-v "$(dirname "$F"):/lora$i:ro,z")
    LIST+="${LIST:+,}/lora$i/$(basename "$F"):$SCALE"
  done
  ARGS+=(--lora-scaled "$LIST")
elif [ -n "$LORA" ]; then
  LORA="$(readlink -f "$LORA")"
  MOUNTS+=(-v "$(dirname "$LORA"):/lora:ro,z"); ARGS+=(--lora "/lora/$(basename "$LORA")")
fi
podman rm -f llm-serve >/dev/null 2>&1 || true
exec podman run --rm --name llm-serve "${GPU[@]}" \
  -p "127.0.0.1:${PORT}:8080" "${MOUNTS[@]}" \
  "$IMAGE" -m "/models/$(basename "$MODEL")" --host 0.0.0.0 --port 8080 \
  -ngl 99 "${PLACE[@]}" -c $((CTX * SLOTS)) -np "$SLOTS" -fa on -t 8 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --alias model --no-webui --metrics "${ARGS[@]}"
