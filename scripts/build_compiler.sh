#!/usr/bin/env bash
# Build llmlang from a pinned commit into work/llmlang-<sha>, without touching
# the source checkout or any installed compiler. Prints the PATH export to use.
# Usage: scripts/build_compiler.sh [git-ref]   (default: the pinned commit)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${LLMLANG_SRC:-$ROOT/../llmlang}"
REF="${1:-$(cat "$ROOT/data_src/llmlang.commit")}"
SHA="$(git -C "$SRC" rev-parse --short=12 "$REF^{commit}")"
OUT="$ROOT/work/llmlang-$SHA"
if [ ! -x "$OUT/target/release/llmlang" ]; then
  mkdir -p "$OUT"
  git -C "$SRC" archive "$SHA" | tar x -C "$OUT"
  (cd "$OUT" && nice cargo build --release >&2)
fi
ln -sfn "llmlang-$SHA" "$ROOT/work/llmlang"
echo "export PATH=$ROOT/work/llmlang:$ROOT/work/llmlang/target/release:\$PATH LLMLANG_LIB=$ROOT/work/llmlang/lib"
