#!/usr/bin/env bash
# HumanEval+ and MBPP+ (evalplus, greedy) against the running llama-server.
# Usage: eval/run_evalplus.sh <run> [base_url]
# Writes results/<run>/evalplus_summary.json with base and plus pass@1.
set -euo pipefail
RUN="$1"; BASE_URL="${2:-http://127.0.0.1:8090/v1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/$RUN/evalplus"
mkdir -p "$OUT"
export OPENAI_API_KEY=none

for DS in humaneval mbpp; do
  # Parallel drop-in for `evalplus.codegen --backend openai --greedy` (same request).
  SAMPLES="$OUT/$DS/model_openai_temp_0.0.jsonl"
  uv run --project "$ROOT" python "$ROOT/eval/evalplus_codegen_parallel.py" \
    --dataset "$DS" --out "$SAMPLES" --base-url "$BASE_URL"
  uv run --project "$ROOT" evalplus.evaluate --dataset "$DS" --samples "$SAMPLES" \
    --parallel 8 --i_just_wanna_run True
done

uv run --project "$ROOT" python - "$OUT" "$ROOT/results/$RUN/evalplus_summary.json" <<'PY'
import json, sys, glob
from pathlib import Path
out, dest = Path(sys.argv[1]), sys.argv[2]
summary = {}
for ds in ("humaneval", "mbpp"):
    f = next(iter(glob.glob(str(out / ds / "*eval_results.json"))), None)
    if not f:
        continue
    ev = json.load(open(f))["eval"]
    n = len(ev)
    base = sum(r[0]["base_status"] == "pass" for r in ev.values())
    plus = sum(r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass" for r in ev.values())
    summary[ds] = {"problems": n, "base_pass@1": base / n, "plus_pass@1": plus / n}
json.dump(summary, open(dest, "w"), indent=2)
print(json.dumps(summary, indent=2))
PY
