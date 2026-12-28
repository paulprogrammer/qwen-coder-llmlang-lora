#!/usr/bin/env bash
# Compare training data with and without argument counts on calls (sft_count, sft_bare),
# three seeds each on Qwen3-Coder 30B. For each run: wait for the cloud job, bring back
# the adapter, score from memory, then compile-and-retry.
# Seeds alternate between versions, so stopping early still leaves matched pairs.
set -uo pipefail
cd "$(dirname "$0")/.."
BASE=models/gguf/moe/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
FAIL=0
for S in "" -s1 -s2; do for V in count bare; do
  RUN="coder30b-lora-v4-$V$S"; LOG="runs/train-$RUN.log"
  until grep -aq 'container busy' "$LOG"; do
    pgrep -f -- "--run $RUN " >/dev/null || { sleep 5; grep -aq 'container busy' "$LOG" || { echo "== $RUN training FAILED"; FAIL=1; continue 2; }; }
    sleep 10
  done
  echo "== $RUN start $(date +%T)"
  if { [ -s "runs/$RUN/loss_curve.csv" ] || scripts/fetch_moe.sh "$RUN"; } > "runs/bench_$RUN.log" 2>&1 \
     && CONDITIONS=zero eval/run_moe.sh "$RUN" "$BASE" "runs/$RUN/lora.gguf" >> "runs/bench_$RUN.log" 2>&1 \
     && eval/run_retry.sh "$RUN" zero "$BASE" "runs/$RUN/lora.gguf" >> "runs/bench_$RUN.log" 2>&1; then
    echo "== $RUN done $(date +%T)"
  else echo "== $RUN FAILED $(date +%T)"; FAIL=1; fi
done; done
echo "== round 11 finished $(date +%T)"; exit $FAIL
