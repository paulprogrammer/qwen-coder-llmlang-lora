#!/usr/bin/env bash
# Write results/<run>/provenance.json: everything needed to tell whether two
# runs are comparable (compiler version, source repo commits, model file hash,
# serving image, eval suite hash).
# Usage: scripts/provenance.sh <run> <model.gguf>
set -euo pipefail
RUN="$1"; GGUF="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rev() { git -C "$1" rev-parse HEAD 2>/dev/null || echo unknown; }
dirty() { [ -z "$(git -C "$1" status --porcelain 2>/dev/null)" ] && echo false || echo true; }
mkdir -p "$ROOT/results/$RUN"
cat > "$ROOT/results/$RUN/provenance.json" <<JSON
{
  "run": "$RUN",
  "date_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "harness_commit": "$(rev "$ROOT")",
  "harness_dirty": $(dirty "$ROOT"),
  "llmlang_version": "$(llmlang --help 2>&1 | head -1)",
  "llmlang_commit": "$(cat "$ROOT/data_src/llmlang.commit")",
  "llmlang_docs_commit": "$(rev "$ROOT/../llmlang-docs")",
  "pepperminto_commit": "$(rev "$ROOT/../pepperminto-enhanced")",
  "gguf": "$(basename "$GGUF")",
  "gguf_sha256": "$(sha256sum "$GGUF" | cut -d' ' -f1)",
  "serve_device": "${DEVICE:-nvidia}",
  "serve_image": "$(podman image inspect "${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-$([ "${DEVICE:-nvidia}" = amd ] && echo vulkan || echo cuda)}" --format '{{.Digest}}' 2>/dev/null)",
  "tasks_sha256": "$(sha256sum "$ROOT/eval/llmlang/tasks.yaml" | cut -d' ' -f1)",
  "spec_sha256": "$(sha256sum "$ROOT/work/llmlang/LLM_SPEC.md" | cut -d' ' -f1)"
}
JSON
