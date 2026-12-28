#!/usr/bin/env bash
# After round10_bench.sh: compile-and-retry for every trained seed, and for the untrained
# models with the specification, which is the workflow training has to beat.
set -uo pipefail
cd "$(dirname "$0")/.."
G=models/gguf/moe
CODER=$G/Qwen3-Coder-30B-A3B-Instruct-GGUF/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
QWEN4=$G/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
while pgrep -f 'scripts/round10_bench.sh' >/dev/null; do sleep 10; done
FAIL=0
go() { echo "== retry $1 $2 start $(date +%T)"; eval/run_retry.sh "$@" || { echo "== retry $1 FAILED"; FAIL=1; }; }
for S in "" -s1 -s2; do go "coder30b-lora-v3$S" zero "$CODER" "runs/coder30b-lora-v3$S/lora.gguf"; done
for S in "" -s1 -s2; do go "qwen4-lora-v3$S" zero "$QWEN4" "runs/qwen4-lora-v3$S/lora.gguf"; done
for S in "" -s1 -s2; do DENSE=1 go "qwen7b-lora-v3$S" zero "models/gguf/qwen7b-lora-v3$S.Q4_K_M.gguf"; done
go coder30b-base spec "$CODER"
go qwen4-base spec "$QWEN4"
echo "== retry all done $(date +%T)"
exit $FAIL
