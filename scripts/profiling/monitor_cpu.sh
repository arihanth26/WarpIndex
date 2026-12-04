#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Sample host memory and load until killed (no external dependencies).
#   scripts/profiling/monitor_cpu.sh <out.csv> [interval_s]
# For per-process peak RSS of a single command prefer:
#   /usr/bin/time -v <command>     (reports "Maximum resident set size")
set -euo pipefail
OUT="${1:?usage: $0 <out.csv> [interval_s]}"
INTERVAL="${2:-1}"
echo "timestamp_utc,mem_total_kb,mem_available_kb,loadavg_1m" > "${OUT}"
while true; do
  total=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
  avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  load=$(cut -d' ' -f1 /proc/loadavg)
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),${total},${avail},${load}" >> "${OUT}"
  sleep "${INTERVAL}"
done
