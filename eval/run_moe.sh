#!/usr/bin/env bash
# Greedy llmlang benchmark for a model served with experts in system RAM.
# Usage: eval/run_moe.sh <run_name> <model.gguf> [adapter.gguf[,adapter.gguf...]]
#
# CONDITIONS=zero skips the pass with the specification in the prompt.
#
# Greedy only: generation is slow with experts on the CPU, and the headline scores
# are greedy. No perplexity, since the full-precision model does not fit locally.
set -euo pipefail
RUN="$1"; GGUF="$2"; LORA="${3:-}"
cd "$(dirname "$0")/.."
eval "$(scripts/build_compiler.sh)"
mkdir -p runs "results/$RUN"
scripts/provenance.sh "$RUN" "$GGUF"
[ -z "$LORA" ] || sha256sum ${LORA//,/ } | awk '{print $1}' > "results/$RUN/adapter_gguf.sha256"
scripts/serve_moe.sh "$GGUF" "$LORA" > "runs/server_$RUN.log" 2>&1 &
trap 'podman rm -f llm-serve >/dev/null 2>&1 || true' EXIT
scripts/wait_server.sh
uv run python eval/run_llmlang_eval.py --run "$RUN" --conditions "${CONDITIONS:-zero,spec}" --samples 0 --workers 2 2>&1 | grep -v 'it/s' | tail -60
uv run python eval/run_holdout_b.py --run "$RUN" --conditions "${CONDITIONS:-zero,spec}" 2>&1 | grep 'pass@1'
uv run python eval/run_llmlang_eval.py --run "$RUN" --final --conditions zero --samples 0 --workers 2 2>&1 | grep -E 'pass@|compile_rate'
