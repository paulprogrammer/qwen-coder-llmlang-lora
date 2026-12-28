#!/usr/bin/env bash
# Train one of the two mixture-of-experts models on Modal, pinned and cost-capped.
# Usage: cloud/moe_run.sh <coder30b|qwen4> <run_name> [extra modal_train.py options]
set -euo pipefail
WHICH="$1"; RUN="$2"; shift 2
cd "$(dirname "$0")/.."
FLAGS="--gguf-lora"
case "$WHICH" in
  coder30b) REPO=Qwen/Qwen3-Coder-30B-A3B-Instruct; REV=b2cff646eb4bb1d68355c01b18ae02e7cf42d120 ;;
  # Only the experts are 4-bit in this build. The extra names are its linear-attention layers.
  qwen4) export LLMLANG_IMAGE=qwen4
         REPO=unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit; REV=ab5757d473d6c4ee62dcbc32548598455d557ecc
         FLAGS="$FLAGS --trust-remote-code --extra-targets in_proj_qkv,in_proj_z,out_proj" ;;
  *) echo "unknown model $WHICH" >&2; exit 2 ;;
esac
exec modal run --detach cloud/modal_train.py --run "$RUN" --repo "$REPO" --revision "$REV" \
  --gpu RTX-PRO-6000 --memory-gib 64 --retries 0 --flags "$FLAGS" "$@"
