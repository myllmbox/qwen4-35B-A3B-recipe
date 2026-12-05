#!/usr/bin/env bash
# Stop and remove the serve container. Weights and caches stay — ./run.sh brings it back fast.
# SIGTERM first (vLLM releases the GPU itself), then remove.
set -euo pipefail
NAME="qwen4-35b-a3b"
if docker ps -aq --filter "name=^${NAME}$" | grep -q .; then
  docker stop -t 30 "$NAME" >/dev/null 2>&1 || true
  docker rm -f "$NAME" >/dev/null 2>&1 && echo "✓ stopped"
else
  echo "· not running"
fi
