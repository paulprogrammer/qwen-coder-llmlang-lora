#!/usr/bin/env bash
# Block until the llama-server on PORT reports healthy (model loaded).
PORT="${1:-8090}"
for _ in $(seq 1 300); do
  curl -sf "127.0.0.1:${PORT}/health" >/dev/null && exit 0
  sleep 1
done
echo "server on ${PORT} not healthy after 300s" >&2; exit 1
