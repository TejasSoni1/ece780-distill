#!/usr/bin/env bash
# Launch (or resume) one DiffPhysDrone training run. Run inside WSL Ubuntu.
#
# usage: launch_run.sh <run_name> <args_file_relative_to_code_dir> [extra main_cuda.py args...]
#   e.g. launch_run.sh A_seed0 configs/single_agent.args --seed 0
#
# Re-running the same command after a crash/reboot auto-resumes from <run_dir>/ckpt/last.pth.
# The loop retries a crashed process up to 5 times; it stops on success (DONE) or NaN loss (NAN marker).
set -u
RUN=$1; shift
ARGS_FILE=$1; shift
CODE=${CODE:-$HOME/ece780/DiffPhysDrone}
RUN_DIR=${RUNS_ROOT:-$HOME/ece780/runs}/$RUN
mkdir -p "$RUN_DIR"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate diffphys
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
cd "$CODE"

BASE_ARGS=$(tr -d '\r' < "$ARGS_FILE" | tr '\n' ' ')
{
  echo "=== $(date -Is) launch $RUN"
  echo "host=$(hostname) commit=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD) dirty_files=$(git status --porcelain | wc -l)"
  echo "torch=$(python -c 'import torch;print(torch.__version__, torch.version.cuda)')"
  echo "cmd: python main_cuda.py $BASE_ARGS --run_dir $RUN_DIR $*"
} >> "$RUN_DIR/launch.log"

for attempt in 1 2 3 4 5; do
  [ -f "$RUN_DIR/DONE" ] && { echo "already DONE" >> "$RUN_DIR/launch.log"; break; }
  [ -f "$RUN_DIR/NAN" ] && { echo "NAN marker present, not restarting" >> "$RUN_DIR/launch.log"; break; }
  echo "$(date -Is) attempt $attempt start" >> "$RUN_DIR/launch.log"
  # shellcheck disable=SC2086
  python main_cuda.py $BASE_ARGS --run_dir "$RUN_DIR" "$@" >> "$RUN_DIR/train.log" 2>&1
  rc=$?
  echo "$(date -Is) attempt $attempt exit code $rc" >> "$RUN_DIR/launch.log"
  if [ $rc -eq 0 ]; then touch "$RUN_DIR/DONE"; break; fi
  sleep 30
done
