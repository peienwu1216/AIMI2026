#!/bin/bash
# Copy completed workstation runs (predictions, configs, histories; no checkpoints) into results/cv_gpu/.
# Uses the already-authenticated SSH master connection; never prompts for a password.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/results/cv_gpu"
mkdir -p "$DEST"
ssh -o ControlPath="$HOME/.ssh/cm-lab03" -o ControlMaster=no -o BatchMode=yes -p "${LAB03_SSH_PORT:-22}" "${LAB03_SSH_HOST:?set LAB03_SSH_HOST=user@workstation}" \
  'cd peienwu/lab03/results/cv && for d in */; do d=${d%/}; grep -q "\"complete\"" "$d/status.json" 2>/dev/null && echo "$d"; done | tar -czf - --exclude="*.pt" -T -' \
  | tar -xzf - -C "$DEST"
for lane in A B; do
  ssh -o ControlPath="$HOME/.ssh/cm-lab03" -o ControlMaster=no -o BatchMode=yes -p "${LAB03_SSH_PORT:-22}" "${LAB03_SSH_HOST:?set LAB03_SSH_HOST=user@workstation}" \
    "cat peienwu/lab03/logs/queue_gpu_$lane.log 2>/dev/null" > "$HERE/logs/queue_gpu_$lane.remote.log" || true
done
ls "$DEST"
