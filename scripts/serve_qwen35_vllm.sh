#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-9B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.45}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
DISABLE_UVICORN_ACCESS_LOG="${DISABLE_UVICORN_ACCESS_LOG:-1}"
DISABLE_LOG_STATS="${DISABLE_LOG_STATS:-1}"

export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

cmd=(
  vllm serve "${MODEL_ID}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
)

if [[ "${ENABLE_PREFIX_CACHING}" != "0" ]]; then
  cmd+=(--enable-prefix-caching)
fi

if [[ "${DISABLE_UVICORN_ACCESS_LOG}" != "0" ]]; then
  cmd+=(--disable-uvicorn-access-log)
fi

if [[ "${DISABLE_LOG_STATS}" != "0" ]]; then
  cmd+=(--disable-log-stats)
fi

exec "${cmd[@]}"
