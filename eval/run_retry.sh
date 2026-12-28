#!/usr/bin/env bash
# Serve a model and run the compile-and-retry benchmark on a finished run.
# Usage: eval/run_retry.sh <run_name> <condition> <model.gguf> [adapter.gguf]
# DENSE=1 serves a model that fits on the GPU with scripts/serve.sh.
set -euo pipefail
RUN="$1"; COND="$2"; GGUF="$3"; LORA="${4:-}"
cd "$(dirname "$0")/.."
eval "$(scripts/build_compiler.sh)"
if [ "${DENSE:-0}" = 1 ]; then scripts/serve.sh "$GGUF" > "runs/server_retry_$RUN.log" 2>&1 &
else scripts/serve_moe.sh "$GGUF" "$LORA" > "runs/server_retry_$RUN.log" 2>&1 & fi
trap 'podman rm -f llm-serve >/dev/null 2>&1 || true' EXIT
scripts/wait_server.sh
uv run python eval/run_retry.py --run "$RUN" --condition "$COND"
