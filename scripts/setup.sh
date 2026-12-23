#!/usr/bin/env bash
# Recreate everything .gitignore excludes, at the versions the published
# results used. Safe to re-run; skips what already exists.
#
# Expects sibling checkouts of the source repos (see README "Inputs"):
#   ../llmlang  ../llmlang-docs  ../pepperminto-enhanced
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

LLAMA_CPP_COMMIT=5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098   # GGUF converter
LCB_COMMIT=28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24         # LiveCodeBench evaluator
LLAMA_IMAGE="ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:f3feddbffb9b4965fd177ab8ac7d979edf5e27fa0b772da15046bec34f50d384"

pin_clone() {  # url dir commit
  if [ ! -d "$2/.git" ]; then
    git clone -q "$1" "$2"
  fi
  git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3"
}

echo "== Python env (uv, Python 3.12, torch cu128)"
uv sync

echo "== Tools"
mkdir -p tools
pin_clone https://github.com/ggml-org/llama.cpp tools/llama.cpp "$LLAMA_CPP_COMMIT"
pin_clone https://github.com/LiveCodeBench/LiveCodeBench tools/LiveCodeBench "$LCB_COMMIT"
podman pull -q "$LLAMA_IMAGE" >/dev/null
podman tag "$LLAMA_IMAGE" ghcr.io/ggml-org/llama.cpp:server-cuda

echo "== Base models"
for m in Qwen2.5-Coder-1.5B-Instruct Qwen2.5-Coder-7B-Instruct; do
  [ -f "models/$m/config.json" ] || uv run hf download "Qwen/$m" --local-dir "models/$m" --exclude '*.md'
done

echo "== External datasets"
mkdir -p data/external/lcb data/external/soi
[ -f data/external/lcb/test6.jsonl ] || curl -sfL -o data/external/lcb/test6.jsonl \
  https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl
[ -f data/external/soi/train.parquet ] || curl -sfL -o data/external/soi/train.parquet \
  https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k/resolve/main/data/train-00000-of-00001.parquet

echo "== Toolchain check"
command -v llmlang >/dev/null || { echo "llmlang not on PATH (build ../llmlang)"; exit 1; }
llmlang --help | head -1
uv run python scripts/verify_tasks.py | tail -1
