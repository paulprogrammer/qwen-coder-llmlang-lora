#!/usr/bin/env bash
# Compile a port and keep a record of every attempt that fails, so the
# (broken source, diagnostic, next working source) triple can become a repair
# training example. Usage: ports/cc.sh <port> ; output: work/ports/<port>
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
P="$1"; SRC="$ROOT/ports/$P/$P.llm"; OUT="$ROOT/work/ports"; LOG="$ROOT/work/ports/attempts/$P"
mkdir -p "$LOG"
export LLMLANG_LIB="$ROOT/work/llmlang/lib" PATH="$ROOT/work/llmlang:$ROOT/work/llmlang/target/release:$PATH"
N="$(printf %03d "$(ls "$LOG" | grep -c '\.llm$')")"
if MSG="$(llm-clang "$SRC" -o "$OUT/$P" 2>&1)"; then
  cp "$SRC" "$LOG/$N.ok.llm"; echo "built $OUT/$P"
else
  cp "$SRC" "$LOG/$N.bad.llm"; printf '%s\n' "$MSG" | sed "s#$ROOT/##g" | tee "$LOG/$N.txt"; exit 1
fi
