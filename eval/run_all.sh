#!/usr/bin/env bash
# Run every benchmark for one model: llmlang (zero + spec), held-out perplexity,
# HumanEval+/MBPP+, LiveCodeBench v6 easy+medium.
#
# Usage: eval/run_all.sh <run_name> <model.gguf> <hf_model_dir> [--4bit] [--general]
#   --general     also run the Python benchmarks (off by default; llmlang is the goal)
#   run_name      results/<run_name>/
#   model.gguf    served by llama.cpp (CUDA container) for generation benchmarks
#   hf_model_dir  base or merged HF checkpoint for the perplexity eval
set -euo pipefail
RUN="$1"; GGUF="$2"; HF="$3"; shift 3
PPL_FLAGS=""; GENERAL=0  # llmlang is the goal; Python benchmarks only with --general
for a in "$@"; do
  case "$a" in
    --4bit) PPL_FLAGS="--load-4bit" ;;
    --general) GENERAL=1 ;;
    --skip-general) GENERAL=0 ;;
  esac
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
eval "$(scripts/build_compiler.sh)"
mkdir -p runs "results/$RUN"
scripts/provenance.sh "$RUN" "$GGUF"

# Perplexity first, while the GPU is free.
podman rm -f llm-serve >/dev/null 2>&1 || true
uv run python eval/heldout_ppl.py --model "$HF" --run "$RUN" $PPL_FLAGS 2>&1 | tail -3

scripts/serve.sh "$GGUF" > "runs/server_$RUN.log" 2>&1 &
trap 'podman rm -f llm-serve >/dev/null 2>&1 || true' EXIT
scripts/wait_server.sh

uv run python eval/run_llmlang_eval.py --run "$RUN" --samples 5 2>&1 | grep -v 'it/s' | tail -5
uv run python eval/run_holdout_b.py --run "$RUN" 2>&1 | grep 'pass@1'
uv run python eval/run_llmlang_eval.py --run "$RUN" --final --conditions zero --samples 5 2>&1 | grep -E 'pass@|compile_rate'
if [ "$GENERAL" = 1 ]; then
  eval/run_evalplus.sh "$RUN" 2>&1 | tail -12
  uv run python eval/run_lcb.py --run "$RUN" 2>&1 | tail -12
fi
uv run python scripts/report.py
