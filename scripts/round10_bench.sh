#!/usr/bin/env bash
# Benchmark the round 10 runs one at a time, each as soon as fetch_moe.sh has brought it back.
# loss_curve.csv is fetched last, so its presence means the adapter is complete.
set -uo pipefail
cd "$(dirname "$0")/.."
G=models/gguf/moe
CODER=$G/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
QWEN4=$G/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
while pgrep -f 'eval/run_moe.sh qwen4-base' >/dev/null; do sleep 5; done
FAIL=0
for RUN in coder30b-lora-v3 coder30b-lora-v3-s1 coder30b-lora-v3-s2 qwen4-lora-v3 qwen4-lora-v3-s1 qwen4-lora-v3-s2; do
  until [ -s "runs/$RUN/loss_curve.csv" ]; do sleep 10; done
  case "$RUN" in coder*) BASE=$CODER ;; *) BASE=$QWEN4 ;; esac
  echo "== $RUN start $(date +%T)"
  if eval/run_moe.sh "$RUN" "$BASE" "runs/$RUN/lora.gguf" > "runs/bench_$RUN.log" 2>&1; then
    echo "== $RUN done $(date +%T)"
  else
    echo "== $RUN FAILED $(date +%T)"; FAIL=1
  fi
done
exit $FAIL
