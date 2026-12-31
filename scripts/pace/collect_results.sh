#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Pack the compact results of both campaigns into one archive for copying off
# PACE (and committing under results/published/). Run on a login node:
#
#   bash ~/scratch/WarpIndex/scripts/pace/collect_results.sh
#   -> ~/scratch/warpindex-results-<date>.tar.gz
#
# Kept: job logs, environment, test logs, SLURM .out files, experiment JSON and
# summaries, runner JSON, Nsight CSV summaries, scaling.jsonl, paper outputs.
# Skipped: raw profiler reports (*.nsys-rep, *.ncu-rep*, *.sqlite, *.qdstrm),
# build trees, and any file over 20 MB (listed in SKIPPED.txt).
set -euo pipefail
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C2="${CAMPAIGN_C2:-$HOME/scratch/WarpIndex-c2}"
C5="${CAMPAIGN_C5:-$HOME/scratch/WarpIndex-c5}"
C6="${CAMPAIGN_C6:-$HOME/scratch/WarpIndex-c6}"
C7="${CAMPAIGN_C7:-$HOME/scratch/WarpIndex-c7}"
C8="${CAMPAIGN_C8:-$HOME/scratch/WarpIndex-c8}"
C9="${CAMPAIGN_C9:-$HOME/scratch/WarpIndex-c9}"
C10="${CAMPAIGN_C10:-$HOME/scratch/WarpIndex-c10}"
STAMP="$(date +%Y-%m-%d)"
STAGE="$(mktemp -d)/pace-${STAMP}"
mkdir -p "${STAGE}"
: > "${STAGE}/SKIPPED.txt"
copy_tree() {  # src_root, dest_name
  local src="$1" dst="${STAGE}/$2"
  [[ -d "${src}/results/pace" ]] || return 0
  ( cd "${src}/results/pace"
    find . -type f \( -name '*.nsys-rep' -o -name '*.ncu-rep*' -o -name '*.sqlite' -o -name '*.qdstrm' \) \
      -printf "$2/%P (profiler report, %s bytes)\n" >> "${STAGE}/SKIPPED.txt"
    find . -type f -size +20M ! \( -name '*.nsys-rep' -o -name '*.ncu-rep*' -o -name '*.sqlite' -o -name '*.qdstrm' \) \
      -printf "$2/%P (%s bytes > 20 MB)\n" >> "${STAGE}/SKIPPED.txt"
    find . -type f -size -20M ! \( -name '*.nsys-rep' -o -name '*.ncu-rep*' -o -name '*.sqlite' -o -name '*.qdstrm' \) \
      -print0 | while IFS= read -r -d '' f; do mkdir -p "${dst}/$(dirname "$f")"; cp -p "$f" "${dst}/$f"; done )
  mkdir -p "${dst}/slurm-out"
  find "${src}" -maxdepth 1 -name 'warpindex-*.out' -size -20M -exec cp -p {} "${dst}/slurm-out/" \;
  echo "$2: $(git -C "${src}" rev-parse --short HEAD) $(git -C "${src}" log -1 --format=%s)" >> "${STAGE}/COMMITS.txt"
}
copy_tree "${C1}" campaign1
copy_tree "${C2}" campaign2
[[ -d "${C5}" ]] && copy_tree "${C5}" campaign5
[[ -d "${C6}" ]] && copy_tree "${C6}" campaign6
[[ -d "${C7}" ]] && copy_tree "${C7}" campaign7
[[ -d "${C8}" ]] && copy_tree "${C8}" campaign8
[[ -d "${C9}" ]] && copy_tree "${C9}" campaign9
[[ -d "${C10}" ]] && copy_tree "${C10}" campaign10
if [[ -d "${C2}/docs/paper/generated" ]]; then
  mkdir -p "${STAGE}/paper-generated"
  cp -p "${C2}"/docs/paper/generated/* "${STAGE}/paper-generated/" 2>/dev/null || true
fi
python3 "${C1}/scripts/pace/campaign_summary.py" "${C1}/results/pace" > "${STAGE}/SUMMARY-campaign1.txt" 2>&1 || true
python3 "${C2}/scripts/pace/campaign_summary.py" "${C2}/results/pace" --campaign2 > "${STAGE}/SUMMARY-campaign2.txt" 2>&1 || true
OUT="$HOME/scratch/warpindex-results-${STAMP}.tar.gz"
tar -czf "${OUT}" -C "$(dirname "${STAGE}")" "pace-${STAMP}"
rm -rf "$(dirname "${STAGE}")"
echo "archive: ${OUT} ($(( $(stat -c %s "${OUT}") / 1024 )) KB)"
echo "skipped files: see SKIPPED.txt inside the archive"
