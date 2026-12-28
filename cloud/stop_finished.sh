#!/usr/bin/env bash
# Stop each run's Modal app as soon as its log reports the job done, because a
# detached app can keep a finished GPU container alive, and billable, for minutes.
# Usage: cloud/stop_finished.sh <run_name>...   (waits until all have ended)
set -uo pipefail
cd "$(dirname "$0")/.."
LEFT=("$@")
while [ ${#LEFT[@]} -gt 0 ]; do
  NEXT=()
  for RUN in "${LEFT[@]}"; do
    LOG="runs/train-$RUN.log"
    APP="$(grep -aoE 'ap-[A-Za-z0-9]{22}' "$LOG" | head -1)"
    if grep -aq 'container busy' "$LOG" && [ -n "$APP" ]; then
      modal app stop --yes "$APP" >/dev/null 2>&1 || modal app stop "$APP" >/dev/null 2>&1
      echo "$(date +%T) stopped $RUN ($APP)"
    elif ! pgrep -f -- "--run $RUN " >/dev/null; then
      echo "$(date +%T) $RUN has no local client and no finished log, app ${APP:-unknown}: check by hand"
    else NEXT+=("$RUN"); fi
  done
  LEFT=("${NEXT[@]}"); [ ${#LEFT[@]} -eq 0 ] || sleep 5
done
