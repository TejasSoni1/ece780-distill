#!/usr/bin/env bash
# Blocks until a NEW line appears in runs/ALERTS.log (or the watchdog dies), then prints the new lines and exits.
# Used by the agent as a single background wait so it is only woken when something needs attention.
A=$HOME/ece780/runs/ALERTS.log
touch "$A"
n0=$(wc -l < "$A")
while true; do
  n=$(wc -l < "$A")
  if [ "$n" -gt "$n0" ]; then tail -n $((n - n0)) "$A"; exit 0; fi
  if ! tmux has-session -t watchdog 2>/dev/null; then echo "$(date -Is) WATCHDOG_GONE"; tail -3 "$HOME/ece780/runs/health.log"; exit 1; fi
  sleep 60
done
