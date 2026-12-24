#!/usr/bin/env bash
# Round 8: merge and benchmark the three-epoch adapter trained on Modal
# (cloud/modal_train.py --run qwen7b-lora-v3-3ep --epochs 3). Rerun to resume.
# Waits for the round 7 unit so the two never share the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet llm-round7; do sleep 10; done
B=models/Qwen2.5-Coder-7B-Instruct
RUN=qwen7b-lora-v3-3ep; OUT=runs/lora-7b-v3-3ep; GGUF=models/gguf/$RUN.Q4_K_M.gguf
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
convert() {
  mkdir -p "results/$RUN"
  cp $OUT/{train_log.json,train_args.json,loss_curve.csv} "results/$RUN/"
  uv run python train/merge_adapter.py $OUT/adapter $B $OUT/merged
  scripts/to_gguf.sh $OUT/merged "$GGUF" Q4_K_M
}
stage 7b-v3-3ep-gguf convert
stage 7b-v3-3ep-eval eval/run_all.sh $RUN "$GGUF" $OUT/merged --4bit
echo ROUND8_DONE
