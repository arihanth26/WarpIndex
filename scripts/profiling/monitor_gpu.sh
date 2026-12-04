#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Sample GPU utilisation / memory / clocks / power with nvidia-smi until killed.
#   scripts/profiling/monitor_gpu.sh <out.csv> [interval_ms]
set -euo pipefail
OUT="${1:?usage: $0 <out.csv> [interval_ms]}"
INTERVAL="${2:-500}"
command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi unavailable" > "${OUT}"; exit 0; }
exec nvidia-smi \
  --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current \
  --format=csv -lms "${INTERVAL}" > "${OUT}"
