#!/usr/bin/env bash
# Round 6: same data and recipe as round 5 with one epoch instead of two, to test
# whether the second epoch overfits. Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-7B-Instruct
RUN=qwen7b-lora-v2-1ep; OUT=runs/lora-7b-v2-1ep; GGUF=models/gguf/$RUN.Q4_K_M.gguf
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
finish_train() {
  mkdir -p "results/$RUN"
  cp $OUT/{train_log.json,train_args.json,loss_curve.csv} "results/$RUN/"
  scripts/to_gguf.sh $OUT/merged "$GGUF" Q4_K_M
}
stage 7b-v2-1ep-train uv run python train/train_lora.py --model $B --out $OUT --epochs 1 --save-steps 40
stage 7b-v2-1ep-gguf finish_train
stage 7b-v2-1ep-eval eval/run_all.sh $RUN "$GGUF" $OUT/merged --4bit
echo ROUND6_DONE
