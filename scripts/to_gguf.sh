#!/usr/bin/env bash
# Convert a Hugging Face model directory to a quantized GGUF.
# Usage: scripts/to_gguf.sh <hf_dir> <out.gguf> [quant]
# quant defaults to Q8_0. Use the SAME quant for a base model and its
# fine-tuned counterpart, or the pre/post comparison is confounded.
set -euo pipefail
HF_DIR="$1"; OUT="$2"; QUANT="${3:-Q8_0}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
F16="${OUT%.gguf}.f16.gguf"
mkdir -p "$(dirname "$OUT")"
uv run --project "$ROOT" python "$ROOT/tools/llama.cpp/convert_hf_to_gguf.py" "$HF_DIR" --outtype f16 --outfile "$F16"
llama-quantize "$F16" "$OUT" "$QUANT"
rm -f "$F16"
ls -lh "$OUT"
