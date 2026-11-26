#!/bin/bash
# Local watchdog for the workstation lanes (run on the Mac; uses the authenticated SSH master socket).
#   bash queue/watch_gpu.sh [done_runs_before_exit]
# Every 5 minutes: if the SSH link is up, re-run launch_gpu.sh (restarts a killed lane; at most
# MAX_RESTARTS times per watchdog) and sync completed runs into results/cv_gpu/.
# Exits, so the caller can react, when: both lanes report QUEUE DONE, a run FAILED, a lane had to be
# restarted, the link has been down for 15 minutes, or N more runs finished (default 6).
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SSH=(ssh -o ControlPath="$HOME/.ssh/cm-lab03" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=15
     -p "${LAB03_SSH_PORT:-22}" "${LAB03_SSH_HOST:?set LAB03_SSH_HOST=user@workstation}")
N="${1:-6}"; MAX_RESTARTS="${MAX_RESTARTS:-3}"
restarts=0; down_since=""
count_done() { cat "$HERE"/logs/queue_gpu_[AB].remote.log 2>/dev/null | grep -c " done "; }
count_failed() { cat "$HERE"/logs/queue_gpu_[AB].remote.log 2>/dev/null | grep -c " FAILED "; }
bash "$HERE/queue/sync_from_workstation.sh" > /dev/null 2>&1
done0=$(count_done); failed0=$(count_failed)
while true; do
  if "${SSH[@]}" true 2>/dev/null; then
    down_since=""
    out=$("${SSH[@]}" 'bash ~/peienwu/lab03/src/queue/launch_gpu.sh 2>&1 < /dev/null' 2>&1)
    if grep -q "started" <<< "$out"; then
      restarts=$((restarts + 1))
      echo "$(date '+%F %T') RESTARTED: $out"
      [ "$restarts" -ge 1 ] && { bash "$HERE/queue/sync_from_workstation.sh" > /dev/null 2>&1; exit 3; }
    fi
    bash "$HERE/queue/sync_from_workstation.sh" > /dev/null 2>&1
    if [ "$(count_failed)" -gt "$failed0" ]; then
      echo "$(date '+%F %T') FAILURE:"; grep -h " FAILED " "$HERE"/logs/queue_gpu_[AB].remote.log | tail -3; exit 2
    fi
    if [ "$(cat "$HERE"/logs/queue_gpu_[AB].remote.log 2>/dev/null | grep -c 'QUEUE DONE')" -ge 2 ]; then
      echo "$(date '+%F %T') ALL DONE ($(count_done) runs)"; exit 0
    fi
    if [ $(( $(count_done) - done0 )) -ge "$N" ]; then
      echo "$(date '+%F %T') PROGRESS: $(count_done) runs done"; tail -n 3 "$HERE"/logs/queue_gpu_[AB].remote.log; exit 0
    fi
  else
    [ -z "$down_since" ] && down_since=$(date +%s)
    if [ $(( $(date +%s) - down_since )) -ge 900 ]; then echo "$(date '+%F %T') LINK DOWN for 15 min"; exit 4; fi
  fi
  sleep 300
done
