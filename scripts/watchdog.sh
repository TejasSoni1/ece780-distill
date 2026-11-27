#!/usr/bin/env bash
# Zero-token health watchdog for the Stage 0 overnight queue. Runs inside WSL in tmux session 'watchdog':
#   tmux new -d -s watchdog 'bash /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/watchdog.sh'
# Every PERIOD s: appends one health line to runs/health.log. Problems go to runs/ALERTS.log (and health.log):
#   - training process alive but metrics.csv not updated for STALL s  -> kill it (queue retries + auto-resumes)
#   - no training process and no stage0 tmux session, queue not finished -> relaunch the queue (resumes)
#   - a launch attempt exited non-zero, a NAN marker appeared, nvidia-smi failed
# Exits (writing QUEUE_DONE to ALERTS.log) when the queue finishes.
RUNS=$HOME/ece780/runs
QUEUE=/mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/overnight_queue.sh
LOG=$RUNS/health.log
ALERTS=$RUNS/ALERTS.log
PERIOD=${PERIOD:-300}
STALL=${STALL:-900}
declare -A seen_bad_exits seen_nan
prev_iter=""; prev_t=""

alert() { echo "$(date -Is) ALERT $*" | tee -a "$ALERTS" >> "$LOG"; }

while true; do
  now=$(date +%s)
  if grep -q "queue finished" "$RUNS/queue.log" 2>/dev/null; then
    echo "$(date -Is) QUEUE_DONE" | tee -a "$ALERTS" >> "$LOG"; exit 0
  fi
  # non-zero exits and NaN markers (report each once)
  for d in "$RUNS"/*/; do
    r=$(basename "$d")
    n=$(grep -c "exit code [1-9]" "$d/launch.log" 2>/dev/null); n=${n:-0}
    if [ "$n" -gt "${seen_bad_exits[$r]:-0}" ]; then
      alert "$r: launch attempt exited non-zero ($n so far); queue retries and auto-resumes. tail: $(tr '\r' '\n' < "$d/train.log" | grep -a -v '^\s*$' | tail -2 | tr '\n' ' ' | cut -c1-300)"
      seen_bad_exits[$r]=$n
    fi
    if [ -f "$d/NAN" ] && [ -z "${seen_nan[$r]}" ]; then alert "$r: NaN loss ($(cat "$d/NAN")); run stopped, queue moves on"; seen_nan[$r]=1; fi
  done
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>&1) || alert "nvidia-smi failed: $gpu"
  pid=$(pgrep -f "python main_cuda.py" | head -1)
  if [ -n "$pid" ]; then
    rd=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o -- '--run_dir [^ ]*' | cut -d' ' -f2)
    m="$rd/metrics.csv"
    age=$(( now - $(stat -c %Y "$m" 2>/dev/null || stat -c %Y /proc/$pid) ))
    last=$(tail -1 "$m" 2>/dev/null)
    it=$(echo "$last" | cut -d, -f1); loss=$(echo "$last" | cut -d, -f5)
    rate="-"
    if [ -n "$prev_iter" ] && [ "$prev_run" = "$rd" ] && [ -n "$it" ]; then
      rate=$(awk -v a="$it" -v b="$prev_iter" -v t="$((now - prev_t))" 'BEGIN{printf "%.2f", (a-b)/t}')
    fi
    echo "$(date -Is) OK run=$(basename "$rd") iter=$it loss=$loss it/s=$rate csv_age=${age}s gpu=[$gpu]" >> "$LOG"
    prev_iter=$it; prev_t=$now; prev_run=$rd
    if [ "$age" -gt "$STALL" ]; then
      alert "$(basename "$rd"): no metrics for ${age}s while pid $pid alive -> killing it; queue will auto-resume from last.pth"
      kill "$pid"; sleep 20; kill -9 "$pid" 2>/dev/null
    fi
  else
    if ! tmux has-session -t stage0 2>/dev/null; then
      alert "no training process and no stage0 tmux session, queue unfinished -> relaunching queue (auto-resume)"
      tmux new -d -s stage0 "bash $QUEUE 2>&1 | tee -a $RUNS/queue.log"
    else
      echo "$(date -Is) BETWEEN_RUNS (no python process; queue alive)" >> "$LOG"
    fi
  fi
  sleep "$PERIOD"
done
