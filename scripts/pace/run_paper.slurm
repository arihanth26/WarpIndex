#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-paper
#SBATCH --output=warpindex-paper-%j.out
#
# Phase 10: build paper figures/tables from both campaigns' measured results.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
cd "${WARPINDEX_ROOT}"
dirs=("${WARPINDEX_ROOT}/results/pace")
[[ -n "${WARPINDEX_C1_RESULTS:-}" && -d "${WARPINDEX_C1_RESULTS}" ]] && dirs+=("${WARPINDEX_C1_RESULTS}")
run_logged figures python scripts/paper/make_figures.py "${dirs[@]}" --out "${WARPINDEX_JOB_DIR}/paper"
cp -r "${WARPINDEX_JOB_DIR}/paper/." docs/paper/generated/
if command -v pdflatex >/dev/null; then
  (cd docs/paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex \
   && pdflatex -interaction=nonstopmode main.tex) > "${WARPINDEX_JOB_DIR}/latex.log" 2>&1 \
   && cp docs/paper/main.pdf "${WARPINDEX_JOB_DIR}/" || log "pdflatex failed (see latex.log)"
else
  log "pdflatex not available on the node: figures/tables only (compile docs/paper/main.tex elsewhere)"
fi
log "paper inputs in ${WARPINDEX_JOB_DIR}/paper and docs/paper/generated"
