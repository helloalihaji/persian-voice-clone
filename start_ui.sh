#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-7865}"
PID_FILE="$DIR/outputs/.ui.pid"
LOG_FILE="$DIR/outputs/studio.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "استودیو هم‌اکنون روی http://127.0.0.1:$PORT در حال اجراست (PID: $(cat "$PID_FILE"))."
  open "http://127.0.0.1:$PORT" 2>/dev/null || true
  exit 0
fi

nohup "$DIR/.venv-omnivoice/bin/uvicorn" server:app \
  --app-dir "$DIR" \
  --host 127.0.0.1 \
  --port "$PORT" \
  </dev/null >"$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
sleep 2
if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "🎙️ استودیو بالا اومد: http://127.0.0.1:$PORT (PID: $(cat "$PID_FILE"))"
  open "http://127.0.0.1:$PORT" 2>/dev/null || true
else
  echo "خطا در اجرای سرور؛ لاگ:"
  cat "$LOG_FILE"
  exit 1
fi
