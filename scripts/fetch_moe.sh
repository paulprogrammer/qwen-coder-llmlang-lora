#!/usr/bin/env bash
# Bring back what a cloud run leaves for benchmarking: the GGUF adapter and the training log.
# Usage: scripts/fetch_moe.sh <run_name>
set -euo pipefail
RUN="$1"; cd "$(dirname "$0")/.."; mkdir -p "runs/$RUN"
F="$(modal volume ls qwen-coder-lora "runs/$RUN/gguf" | grep -o 'runs/.*\.gguf')"
modal volume get --force qwen-coder-lora "$F" "runs/$RUN/lora.gguf" >/dev/null
modal volume get --force qwen-coder-lora "runs/$RUN/train_log.json" "runs/$RUN/train_log.json" >/dev/null
modal volume get --force qwen-coder-lora "runs/$RUN/loss_curve.csv" "runs/$RUN/loss_curve.csv" >/dev/null
ls -l "runs/$RUN"
