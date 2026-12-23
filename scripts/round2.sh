#!/usr/bin/env bash
# Round 2 on the 1.5B: base rerun under llmlang 2.0, then two LoRAs that differ
# only in training data (corpus only vs corpus + synthetic). Safe to rerun
# after an interruption: finished stages leave a marker and are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
B=models/Qwen2.5-Coder-1.5B-Instruct
mkdir -p runs/done
stage() { local m="runs/done/$1"; shift; [ -e "$m" ] && return 0; echo "== $(date +%T) $m"; "$@"; sync; touch "$m"; }
finish_train() {
  mkdir -p "results/qwen1.5b-lora-v2-$1"
  cp runs/lora-1.5b-v2-"$1"/{train_log.json,train_args.json,loss_curve.csv} "results/qwen1.5b-lora-v2-$1/"
  scripts/to_gguf.sh "runs/lora-1.5b-v2-$1/merged" "models/gguf/qwen1.5b-lora-v2-$1.Q8_0.gguf"
}
stage base-eval eval/run_all.sh qwen1.5b-base-v2 models/gguf/qwen1.5b-base.Q8_0.gguf $B --skip-general
for v in corpus:data/sft_corpus full:data/sft; do
  n=${v%%:*}; d=${v#*:}
  stage "$n-train" uv run python train/train_lora.py --model $B --out "runs/lora-1.5b-v2-$n" \
    --train "$d/train.jsonl" --val "$d/val.jsonl" --epochs 2
  stage "$n-gguf" finish_train "$n"
  if [ "$n" = corpus ]; then g=--skip-general; else g=; fi
  stage "$n-eval" eval/run_all.sh "qwen1.5b-lora-v2-$n" "models/gguf/qwen1.5b-lora-v2-$n.Q8_0.gguf" "runs/lora-1.5b-v2-$n/merged" $g
done
echo ROUND2_DONE
