#!/usr/bin/env bash
# Does the rare-feature data (data/sft_v5) help Qwen3-Coder 30B?
# Baseline: the three v4 seeds trained with @N. Everything is served from the AMD GPU
# and scored on the corrected modpow prompt, so only runs named here are comparable.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=models/gguf/moe/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
FAIL=0; export CONDITIONS=zero DEVICE=amd
go() { echo "== $1 start $(date +%T)"; if eval/run_moe.sh "$1" "$BASE" "$2" > "runs/bench_$1.log" 2>&1; then echo "== $1 done $(date +%T)"; else echo "== $1 FAILED $(date +%T)"; FAIL=1; fi; }
for S in "" -s1 -s2; do go "coder30b-lora-v4-count$S-r13" "runs/coder30b-lora-v4-count$S/lora.gguf"; done
for RUN in coder30b-lora-v5; do
  LOG="runs/train-$RUN.log"
  until grep -aq 'container busy' "$LOG"; do
    pgrep -f -- "--run $RUN " >/dev/null || { sleep 5; grep -aq 'container busy' "$LOG" || { echo "== $RUN training FAILED"; exit 1; }; }
    sleep 10
  done
  scripts/fetch_moe.sh "$RUN" > "runs/fetch_$RUN.log" 2>&1 || { echo "== $RUN fetch FAILED"; exit 1; }
  go "$RUN-r13" "runs/$RUN/lora.gguf"
done
echo "== round 13 finished $(date +%T)"; exit $FAIL
