#!/usr/bin/env bash
# Stop a training unit before the battery runs flat. Some laptops draw more
# than the charger supplies under GPU load, so "plugged in" is not enough.
# Usage: scripts/battery_guard.sh <systemd-user-unit> [min-percent]
set -u
UNIT=$1; MIN=${2:-25}
BAT=$(ls -d /sys/class/power_supply/BAT* 2>/dev/null | head -1)
[ -n "$BAT" ] || { echo "no battery, nothing to guard"; exit 0; }
while systemctl --user is-active --quiet "$UNIT"; do
  if [ "$(cat "$BAT/status")" = Discharging ] && [ "$(cat "$BAT/capacity")" -le "$MIN" ]; then
    echo "$(date +%T) battery at $(cat "$BAT/capacity")%, stopping $UNIT"
    systemctl --user stop "$UNIT"; podman rm -f llm-serve >/dev/null 2>&1
    exit 0
  fi
  sleep 15
done
echo "$(date +%T) $UNIT finished, battery at $(cat "$BAT/capacity")%"
