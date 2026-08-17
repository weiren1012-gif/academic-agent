#!/bin/bash
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="/home/fn01/server-monitor/venv/bin/python"
LOG="$DIR/app.log"
cd "$DIR" || exit 1
while true; do
    echo "[$(date '+%F %T')] academic-agent starting" >> "$LOG"
    "$PY" "$DIR/app.py" >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] academic-agent exited, restarting in 3s" >> "$LOG"
    sleep 3
done
