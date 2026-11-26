#!/bin/bash
# Experiment runner shared by the GPU workstation and the local Mac.
#   bash queue/run_queue.sh queue/experiments.tsv gpu    # on the workstation (inside ~/peienwu/lab03)
#   bash queue/run_queue.sh queue/experiments.tsv mac    # on the Mac (Apple GPU)
#   REVERSE=1 bash queue/run_queue.sh queue/experiments.tsv gpu B   # a second lane
# The list is re-read before every run, so it can be edited while the runner is alive.
# A run is skipped when it is already complete here (or, on the Mac, on the workstation).
#
# Several runners ("lanes") may share one list: each run is claimed with an atomic mkdir in
# logs/locks/, so no run is executed twice. REVERSE=1 walks the list from the bottom, so two
# lanes start at opposite ends and meet in the middle.
# GPU mode starts a run only when the shared GPU has >= NEED_MIB free for a few consecutive
# minutes and caps the run at min(MAX_FRACTION, (free - 6 GiB) / total) of the GPU memory,
# so other users' jobs keep their memory. An interrupted run resumes from its finished folds.
set -uo pipefail
QUEUE="$1"; MACHINE="$2"
NEED_MIB="${NEED_MIB:-16000}"
MAX_FRACTION="${MAX_FRACTION:-0.45}"
REVERSE="${REVERSE:-0}"
LANE="${3:-main}"  # optional third argument: lane name (shown in logs and process list)
HERE="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$MACHINE" = gpu ]; then
  source "$HOME/peienwu/lab03/scripts/env.sh"
  SRC="$LAB/src"; RESULTS="$LAB/results/cv"; LOGS="$LAB/logs"; PY=python
  COMMON=(--data-root "$LAB/data" --results-dir "$RESULTS" --sample-csv "$SRC/test_data_sample.csv"
          --folds-file "$LAB/splits/folds_k5_seed0.csv"
          --raddino-weights "$LAB/weights/rad-dino/backbone_compatible.safetensors"
          --device cuda --workers 16 --threads 8 --save-checkpoints)
else
  SRC="$HERE"; RESULTS="$SRC/results/cv"; LOGS="$SRC/logs"; PY="$SRC/.venv/bin/python"
  COMMON=(--results-dir "$RESULTS" --folds-file "$SRC/results/cv/r18a1-384-e12/folds.csv"
          --device mps --workers 8 --threads 4)
  REMOTE=(ssh -o ControlPath="$HOME/.ssh/cm-lab03" -o ControlMaster=no -o BatchMode=yes -o ConnectTimeout=10
          -p "${LAB03_SSH_PORT:-22}" "${LAB03_SSH_HOST:?set LAB03_SSH_HOST=user@workstation}")
fi
LOCKS="$LOGS/locks"
mkdir -p "$RESULTS" "$LOGS" "$LOCKS"
cd "$SRC"

log() { echo "$(date '+%F %T') [$LANE] $*"; }
complete_here() { [ -f "$RESULTS/$1/status.json" ] && grep -q '"complete"' "$RESULTS/$1/status.json"; }
complete_remote() {  # Mac only; best effort (false when the SSH link is down)
  [ "$MACHINE" = mac ] && "${REMOTE[@]}" "grep -q '\"complete\"' peienwu/lab03/results/cv/$1/status.json" 2>/dev/null
}
listing() { if [ "$REVERSE" = 1 ]; then tac "$QUEUE"; else cat "$QUEUE"; fi; }
FRACTION=""
wait_gpu() {  # wait_gpu <consecutive minutes>
  local streak=0 total used free line
  while true; do
    line="$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>&1 | head -1 | tr -d ',')"
    read -r total used <<< "$line"
    if ! [[ "$total" =~ ^[0-9]+$ && "$used" =~ ^[0-9]+$ ]]; then
      log "nvidia-smi gave no reading ($line); retrying"; sleep 60; continue
    fi
    free=$(( total - used ))
    if [ "$free" -ge "$NEED_MIB" ]; then streak=$(( streak + 1 )); else streak=0; fi
    if [ "$streak" -ge "$1" ]; then
      FRACTION=$("$PY" -c "print(round(min($MAX_FRACTION, max(0.08, ($free - 6144) / $total)), 3))")
      log "GPU free=${free} MiB -> memory fraction ${FRACTION}"
      return
    fi
    [ "$streak" -eq 0 ] && log "waiting: GPU free=${free} MiB (< ${NEED_MIB})"
    sleep 60
  done
}

first=1
while true; do
  next=""; nextargs=""
  while IFS=$'\t' read -r name args; do
    [[ -z "${name// }" || "$name" == \#* ]] && continue
    complete_here "$name" && continue
    [ -d "$LOCKS/$name" ] && continue  # claimed by another lane
    [ "$(cat "$LOGS/$name.failures" 2>/dev/null | wc -l)" -ge 2 ] && continue
    if complete_remote "$name"; then log "skip $name (complete on workstation)"; continue; fi
    next="$name"; nextargs="$args"; break
  done <<< "$(listing)"
  if [ -z "$next" ]; then log "QUEUE DONE"; break; fi
  extra=()
  if [ "$MACHINE" = gpu ]; then
    wait_gpu $([ "$first" = 1 ] && echo 5 || echo 2)
    extra=(--gpu-mem-fraction "$FRACTION")
  fi
  first=0
  mkdir "$LOCKS/$next" 2>/dev/null || continue  # another lane took it while this one waited
  if compgen -G "$RESULTS/$next/fold*_result.npz" > /dev/null && [ -f "$RESULTS/$next/folds.csv" ]; then
    extra+=(--resume)
    log "start $next (resuming finished folds)"
  else
    rm -rf "$RESULTS/$next"
    : > "$LOGS/$next.log"
    log "start $next"
  fi
  # shellcheck disable=SC2086
  "$PY" cv_train.py --run-name "$next" "${COMMON[@]}" "${extra[@]}" $nextargs >> "$LOGS/$next.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "done $next: $(grep COMPLETE "$LOGS/$next.log" | tail -1)"
  else
    log "FAILED $next (exit $rc): $(grep -E 'Error|error' "$LOGS/$next.log" | tail -1 | cut -c1-200)"
    echo "$(date '+%F %T') exit $rc" >> "$LOGS/$next.failures"
    rmdir "$LOCKS/$next"
    sleep 30
  fi
done
