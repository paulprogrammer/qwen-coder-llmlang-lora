#!/usr/bin/env bash
# Round 3 on the 1.5B: does helper-first order help, and do integer loops help
# on top of it? Compare with qwen1.5b-lora-v2-full. Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-1.5B-Instruct
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
finish_train() {
  mkdir -p "results/qwen1.5b-lora-v3-$1"
  cp runs/lora-1.5b-v3-"$1"/{train_log.json,train_args.json,loss_curve.csv} "results/qwen1.5b-lora-v3-$1/"
  scripts/to_gguf.sh "runs/lora-1.5b-v3-$1/merged" "models/gguf/qwen1.5b-lora-v3-$1.Q8_0.gguf"
}
for v in order:data/sft_order loops:data/sft; do
  n=${v%%:*}; d=${v#*:}
  stage "v3-$n-train" uv run python train/train_lora.py --model $B --out "runs/lora-1.5b-v3-$n" \
    --train "$d/train.jsonl" --val "$d/val.jsonl" --epochs 2
  stage "v3-$n-gguf" finish_train "$n"
  if [ "$n" = order ]; then g=--skip-general; else g=; fi
  stage "v3-$n-eval" eval/run_all.sh "qwen1.5b-lora-v3-$n" "models/gguf/qwen1.5b-lora-v3-$n.Q8_0.gguf" "runs/lora-1.5b-v3-$n/merged" $g
done
echo ROUND3_DONE
