#!/usr/bin/env bash
# Round 5: the 7B again, same recipe as round 4, with task descriptions taken
# from the `// Prompt:` hints in the source repos. Rerun to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-7B-Instruct
RUN=qwen7b-lora-v2; OUT=runs/lora-7b-v2; GGUF=models/gguf/$RUN.Q4_K_M.gguf
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
finish_train() {
  mkdir -p "results/$RUN"
  cp $OUT/{train_log.json,train_args.json,loss_curve.csv} "results/$RUN/"
  scripts/to_gguf.sh $OUT/merged "$GGUF" Q4_K_M
}
stage 7b-v2-train uv run python train/train_lora.py --model $B --out $OUT --epochs 2 --save-steps 40
stage 7b-v2-gguf finish_train
stage 7b-v2-eval eval/run_all.sh $RUN "$GGUF" $OUT/merged --4bit
echo ROUND5_DONE
