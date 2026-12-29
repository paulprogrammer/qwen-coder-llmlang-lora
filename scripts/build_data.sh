#!/usr/bin/env bash
# Build data/sft/{train,val}.jsonl from the source repos and the public
# self-oss-instruct set. CPU only. Run scripts/setup.sh first.
# The exact data behind the 7B v3 results needs the compiler pin and sources of
# commit f0c419d: check that out, then pass --published. Expected there:
#   train sha256 1810431d919bf6d4..., val cad6cf1d80a507b5...
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(scripts/build_compiler.sh)"
step() { echo "== $(date +%T) $*"; "$@"; }
step uv run python scripts/verify_tasks.py | tail -1     # answer key
step uv run python scripts/build_units.py                # compile-verified corpus slices
step uv run python scripts/build_repairs.py              # negative tests to repair traces
step uv run python synth/translate_pool.py               # Python to llmlang, verified
step uv run python synth/targeted.py                     # hand-written, verified
step uv run python synth/loops.py                        # integer loops, verified
step uv run python synth/coverage.py                     # rare features, verified; used with --coverage
step uv run python scripts/build_sft.py "$@"
sha256sum data/sft/train.jsonl data/sft/val.jsonl
