#!/usr/bin/env bash
# Round 4: the 7B LoRA on the round 3 recipe, then the untrained 7B on the same
# suites and compiler. About 6.2 GiB of VRAM peak. Rerun to resume: training
# continues from its last checkpoint, finished stages are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-7B-Instruct
RUN=qwen7b-lora-v1; OUT=runs/lora-7b-v1; GGUF=models/gguf/$RUN.Q4_K_M.gguf
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
finish_train() {
  mkdir -p "results/$RUN"
  cp $OUT/{train_log.json,train_args.json,loss_curve.csv} "results/$RUN/"
  scripts/to_gguf.sh $OUT/merged "$GGUF" Q4_K_M
}
stage 7b-train uv run python train/train_lora.py --model $B --out $OUT --epochs 2 --save-steps 40
stage 7b-gguf finish_train
stage 7b-eval eval/run_all.sh $RUN "$GGUF" $OUT/merged --4bit
stage 7b-base-eval eval/run_all.sh qwen7b-base-v2 models/gguf/qwen7b-base.Q4_K_M.gguf $B --4bit --skip-general
echo ROUND4_DONE
