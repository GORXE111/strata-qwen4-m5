#!/bin/bash
# Qwen4-35B-A3B on a 16GB Apple M5 (zero sudo) - strata v16 (Balanced192K-Turbo Q5, KL=0.00000000 vs v12.1 reference)
# Usage:
#   ./run-qwen4.sh                 # Default: Balanced192K-Turbo Q5 + DFlash2 v16 (192K + Vision; AIME ~27 / edit ~26-28 / code ~18-19 tok/s; 531 MiB free)
#   ./run-qwen4.sh --192k          # Balanced192K-Turbo Q5 v16, plain T=1 (no drafter; 4K prefill ~270 tok/s; 578 MiB free)
#   ./run-qwen4.sh --192k-high     # Same as --192k with reasoning_effort=high by default (official AIME 2025-I 13/15)
#   ./run-qwen4.sh --stop          # Stop the server
#   ./run-qwen4.sh --status        # Health check
#   ./run-qwen4.sh --fg            # Run in the foreground
# Env: QWEN4_NO_WARM=1 skips the background prompt-kernel warm-up after start.

set -euo pipefail

PY="__STRATA_HOME__/terminal/0.1.75.2/python/bin/python3"
SERVER="__STRATA_HOME__/terminal/0.1.75.2/serve/server.py"
CONFIG="__ENGINE_DIR__/qwen4-balanced-192k-df2.json"
LABEL="Balanced192K-Turbo Q5 + DFlash2 v16 (192K + Vision, KL=0, 531 MiB free)"
MODEL_LABEL="qwen4-35b-a3b-balanced"
PIDFILE="__ENGINE_DIR__/strata-qwen4.pid"
SRVLOG="__ENGINE_DIR__/strata-qwen4-server.log"
PORT=8080

case "${1:-}" in
  --192k-df2|--df2|--math-fast)
    shift ;;
  --192k|--t1|--turbo|--balanced-192k)
    CONFIG="__ENGINE_DIR__/qwen4-balanced-192k.json"
    LABEL="Balanced192K-Turbo Q5 v16, plain T=1 (192K + Vision, KL=0, 578 MiB free)"
    shift ;;
  --192k-high|--math|--high)
    CONFIG="__ENGINE_DIR__/qwen4-balanced-192k-high.json"
    LABEL="Balanced192K-Turbo Q5 v16 High (effort=high default, 192K + Vision)"
    shift ;;
esac

stop_srv() {
  if [[ -f "$PIDFILE" ]]; then
    PID=$(cat "$PIDFILE" 2>/dev/null || true)
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
      kill "$PID" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$PID" 2>/dev/null || break
        sleep 0.5
      done
    fi
    rm -f "$PIDFILE"
  fi
  pkill -f "qwen4-balanced-192k" 2>/dev/null || true
  pkill -f "__ENGINE_DIR__/strata " 2>/dev/null || true
}

case "${1:-}" in
  --stop)
    stop_srv
    echo "Stopped Strata Qwen4 server."
    exit 0
    ;;
  --status)
    if curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo ""
      exit 0
    else
      echo "Strata Qwen4 server is not running on port $PORT."
      exit 1
    fi
    ;;
  --fg)
    exec "$PY" "$SERVER" --engine strata --config "$CONFIG" --host 127.0.0.1 --port "$PORT" --no-api-key
    ;;
esac

if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "Strata Qwen4 server is already running on http://127.0.0.1:$PORT (use --stop first to switch modes)"
  curl -fsS "http://127.0.0.1:$PORT/health"; echo ""
  exit 0
fi

stop_srv
nohup "$PY" "$SERVER" --engine strata --config "$CONFIG" --host 127.0.0.1 --port "$PORT" --no-api-key >"$SRVLOG" 2>&1 </dev/null &
echo $! > "$PIDFILE"

echo "Starting Strata Qwen4-35B-A3B [$LABEL]..."
for i in $(seq 1 90); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "Ready in ${i}s:"
    echo "  OpenAI API:    http://127.0.0.1:$PORT/v1  (model: $MODEL_LABEL)"
    echo "  Anthropic API: http://127.0.0.1:$PORT"
    echo "  Web UI:        http://127.0.0.1:$PORT/"
    curl -fsS "http://127.0.0.1:$PORT/health"; echo ""
    # pre-compile the prompt-chain kernels now (~13 s once per start) instead of on the first long user prompt
    if [[ "${QWEN4_NO_WARM:-0}" != "1" ]]; then
      WARM_TXT=$(printf 'The quick brown fox jumps over the lazy dog near the quiet river bank every autumn morning. %.0s' $(seq 1 40))
      ( curl -fsS -m 120 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
          -d "{\"model\":\"$MODEL_LABEL\",\"messages\":[{\"role\":\"user\",\"content\":\"$WARM_TXT Reply OK.\"}],\"max_tokens\":1,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
          >/dev/null 2>&1 & )
      echo "  (prompt kernels warming up in the background, ~15 s)"
    fi
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Server failed to start. Tail of $SRVLOG:" >&2
    tail -n 25 "$SRVLOG" >&2
    exit 1
  fi
  sleep 1
done
echo "Timed out waiting for Strata server. Check $SRVLOG" >&2
exit 1
