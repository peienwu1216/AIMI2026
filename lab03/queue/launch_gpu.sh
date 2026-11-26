#!/bin/bash
# Start (or restart) the two workstation lanes; safe to call repeatedly.
#   bash ~/peienwu/lab03/src/queue/launch_gpu.sh
# Lane A walks queue/experiments_gpu.tsv from the top (ViTs first), lane B from the bottom
# (ResNet18 ablations first). A lane that is still alive is left alone. Claims (logs/locks/<run>)
# whose run is neither complete nor being trained are released first, so an interrupted run is
# picked up again and resumes from its finished folds.
set -uo pipefail
source "$HOME/peienwu/lab03/scripts/env.sh"
cd "$LAB/src"
QUEUE=queue/experiments_gpu.tsv
mkdir -p "$LAB/logs/locks"
me=$(id -u)

for lock in "$LAB"/logs/locks/*/; do
  [ -d "$lock" ] || continue
  name=$(basename "$lock")
  grep -qs '"complete"' "$LAB/results/cv/$name/status.json" && continue
  pgrep -u "$me" -f -- "--run-name $name " > /dev/null && continue
  rmdir "$lock" && echo "released stale claim: $name"
done

start_lane() {  # start_lane <name> <reverse> <need MiB> <max fraction>
  if pgrep -u "$me" -f "run_queue.sh $QUEUE gpu $1\$" > /dev/null; then
    echo "lane $1 already running"; return
  fi
  REVERSE=$2 NEED_MIB=$3 MAX_FRACTION=$4 setsid nohup bash queue/run_queue.sh "$QUEUE" gpu "$1" \
    >> "$LAB/logs/queue_gpu_$1.log" 2>&1 < /dev/null &
  echo "lane $1 started (pid $!)"
}
start_lane A 0 16000 0.40
start_lane B 1 12000 0.30
