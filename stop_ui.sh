#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/outputs/.ui.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID"
    echo "استودیو متوقف شد (PID: $PID)."
  fi
  rm -f "$PID_FILE"
else
  echo "سروری در حال اجرا نبود."
fi
