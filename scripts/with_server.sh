#!/usr/bin/env bash
# Start one job-scoped vLLM server, run the supplied command, and stop that server.
set -euo pipefail
: "${MODEL:?Set MODEL to a checkpoint}"
export SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-policy}
PORT=${PORT:-$(( 55000 + ${SLURM_JOB_ID:-$$} % 5000 ))}
export OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1"
export OPENAI_MODEL="$SERVED_MODEL_NAME"
export OPENAI_API_KEY=${OPENAI_API_KEY:-EMPTY}
LOG_DIR=${LOG_DIR:-logs}
mkdir -p "$LOG_DIR"
python -m vllm.entrypoints.openai.api_server --model "$MODEL" \
  --served-model-name "$SERVED_MODEL_NAME" --port "$PORT" \
  --max-model-len "${MAX_MODEL_LEN:-16384}" \
  >"$LOG_DIR/server-${SLURM_JOB_ID:-$$}.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
ready=0
for ((i=0; i<300; i++)); do
  kill -0 "$server_pid" 2>/dev/null || { echo 'Model server exited' >&2; exit 1; }
  if curl --fail --silent "http://127.0.0.1:$PORT/health" >/dev/null; then ready=1; break; fi
  sleep 2
done
(( ready )) || { echo 'Model server did not become ready' >&2; exit 1; }
"$@"
