#!/usr/bin/env bash
# Two local checks on Qwen3-Coder 30B, no training:
# 1. Average the three seeds trained with @N, one attempt per task.
# 2. Rerun seed 3407 on the AMD GPU, to see whether scores match the NVIDIA setup.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=models/gguf/moe/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
R=runs/coder30b-lora-v4-count; FAIL=0; export CONDITIONS=zero
go() { echo "== $1 start $(date +%T)"; if eval/run_moe.sh "$1" "$BASE" "$2" > "runs/bench_$1.log" 2>&1; then echo "== $1 done $(date +%T)"; else echo "== $1 FAILED $(date +%T)"; FAIL=1; fi; }
go coder30b-lora-v4-count-avg "$R/lora.gguf,$R-s1/lora.gguf,$R-s2/lora.gguf"
DEVICE=amd go coder30b-lora-v4-count-amd "$R/lora.gguf"
echo "== finished $(date +%T)"; exit $FAIL
