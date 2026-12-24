#!/usr/bin/env bash
# Round 9: merge and benchmark the seed 1 and seed 2 repeats of 7B v3, trained with
#   modal run --detach cloud/modal_train.py --run qwen7b-lora-v3-s<N> --epochs 2 --seed <N>
# and downloaded to runs/lora-7b-v3-s<N>. Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-7B-Instruct
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
convert() {
  mkdir -p "results/$RUN"
  cp $OUT/{train_log.json,train_args.json,loss_curve.csv} "results/$RUN/"
  uv run python train/merge_adapter.py $OUT/adapter $B $OUT/merged
  scripts/to_gguf.sh $OUT/merged "$GGUF" Q4_K_M
}
for N in 2 1; do
  RUN=qwen7b-lora-v3-s$N; OUT=runs/lora-7b-v3-s$N; GGUF=models/gguf/$RUN.Q4_K_M.gguf
  # loss_curve.csv is the last file the download fetches
  for _ in $(seq 360); do [ -s $OUT/loss_curve.csv ] && break; sleep 10; done
  stage 7b-v3-s$N-gguf convert
  stage 7b-v3-s$N-eval eval/run_all.sh $RUN "$GGUF" $OUT/merged --4bit
done
echo ROUND9_DONE
