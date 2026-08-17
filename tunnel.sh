#!/bin/bash
CF="/home/fn01/.local/bin/cloudflared"
LOG="/home/fn01/academic-agent/tunnel.log"
while true; do
    echo "[$(date '+%F %T')] tunnel starting" >> "$LOG"
    "$CF" tunnel --url http://localhost:8200 --no-autoupdate >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] tunnel exited, restarting in 3s" >> "$LOG"
    sleep 3
done
