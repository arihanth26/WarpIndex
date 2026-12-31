#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 10 (Phase 12, round 3): same jobs as campaign 9 after fixing a
# host-side slowdown (the AND match estimate ran for every query in every
# planner mode). Re-measures QPS for all methods.
#   c10-corr-a100        build sm_80 + all tests
#   c10-tags-synth-a100  exp_tags, SIFT1M + synthetic tags (all methods)
#   c10-tags-yfcc-a100   exp_tags, YFCC-10M, 10K queries; no post-filter (too slow at 10M
#                       in Python); cuVS on the first 2,000 queries
#
#   cd ~/scratch/WarpIndex && git pull -q && bash scripts/pace/submit_campaign10.sh [--dry-run]
#
# Uses its own checkout (~/scratch/WarpIndex-c10) so jobs still queued from
# earlier campaigns keep their source tree.
set -euo pipefail
DRY=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C10="${CAMPAIGN_C10:-$HOME/scratch/WarpIndex-c10}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")

if [[ "${DRY}" == "0" ]] && squeue -u "$USER" -h -o "%j" | grep -q "warpindex-c10-"; then
  echo "ERROR: campaign-10 jobs are already queued; wait or scancel them first." >&2
  exit 1
fi
if [[ ! -d "${C10}/.git" ]]; then
  git clone -q "$(git -C "${C1}" remote get-url origin)" "${C10}"
fi
git -C "${C10}" fetch -q origin
git -C "${C10}" checkout -q main
git -C "${C10}" reset -q --hard origin/main
cd "${C10}"
echo "campaign-10 checkout ${C10} at $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
[[ -f "${DATA}/sift-128-euclidean.hdf5" ]] || \
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download.sh sift-128-euclidean || echo "WARNING: SIFT download failed"

BASE="ALL,WARPINDEX_ROOT=${C10},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA}"
A="${BASE},WARPINDEX_CUDA_ARCH=80,WARPINDEX_BUILD_DIR=${C10}/build/c10-sm80"
submit() {
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C10}/warpindex-${name}-%j.out"
             --chdir="${C10}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
[[ -f "${DATA}/yfcc100M/GT.public.ibin" ]] || \
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download_yfcc.sh || echo "WARNING: YFCC download failed"
CA=$(submit c10-corr-a100 --gres=gpu:a100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
     --export="${A},WARPINDEX_REBUILD=1" "${C10}/scripts/pace/run_correctness.slurm")
SY=$(submit c10-tags-synth-a100 "--dependency=afterok:${CA}" --gres=gpu:a100:1 --cpus-per-task=16 --mem=96G -t 03:00:00 \
     --export="${A},WARPINDEX_EXPERIMENTS=exp_tags:--dataset synthetic --base sift-128-euclidean" \
     "${C10}/scripts/pace/run_experiment.slurm")
YF=$(submit c10-tags-yfcc-a100 "--dependency=afterok:${CA}" --gres=gpu:a100:1 --cpus-per-task=16 --mem=160G -t 03:00:00 \
     --export="${A},WARPINDEX_EXPERIMENTS=exp_tags:--dataset yfcc-10M --max-queries 10000 --nlist 16384 --cuvs-max-queries 2000 --methods warpindex-planner+warpindex-aware+warpindex-unaware+warpindex-exact+cuvs" \
     "${C10}/scripts/pace/run_experiment.slurm")
JOBS="${SY} ${YF}"
[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 10 submitted from ${C10}.
  check job ${CA} (A100) -> ${JOBS}
  If ${CA} fails: scancel ${JOBS}   (and paste: tail -40 ${C10}/warpindex-c10-corr-a100-${CA}.out)
MSG
cat <<MSG
When squeue is empty, pack and copy results:
  bash ${C10}/scripts/pace/collect_results.sh
  (then scp the archive to your Mac and tell Claude "copied")
MSG
