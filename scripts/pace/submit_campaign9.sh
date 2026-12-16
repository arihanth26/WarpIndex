#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 9 (Phase 12, round 2): cost-based planner (default), AND match
# estimate, exact path split over several blocks.
#   c9-corr-a100        build sm_80 + all tests
#   c9-tags-synth-a100  exp_tags, SIFT1M + synthetic tags (all methods)
#   c9-tags-yfcc-a100   exp_tags, YFCC-10M, 10K queries; no post-filter (too slow at 10M
#                       in Python); cuVS on the first 2,000 queries
#
#   cd ~/scratch/WarpIndex && git pull -q && bash scripts/pace/submit_campaign9.sh [--dry-run]
#
# Uses its own checkout (~/scratch/WarpIndex-c9) so jobs still queued from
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
C9="${CAMPAIGN_C9:-$HOME/scratch/WarpIndex-c9}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")

if [[ "${DRY}" == "0" ]] && squeue -u "$USER" -h -o "%j" | grep -q "warpindex-c9-"; then
  echo "ERROR: campaign-9 jobs are already queued; wait or scancel them first." >&2
  exit 1
fi
if [[ ! -d "${C9}/.git" ]]; then
  git clone -q "$(git -C "${C1}" remote get-url origin)" "${C9}"
fi
git -C "${C9}" fetch -q origin
git -C "${C9}" checkout -q main
git -C "${C9}" reset -q --hard origin/main
cd "${C9}"
echo "campaign-9 checkout ${C9} at $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
[[ -f "${DATA}/sift-128-euclidean.hdf5" ]] || \
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download.sh sift-128-euclidean || echo "WARNING: SIFT download failed"

BASE="ALL,WARPINDEX_ROOT=${C9},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA}"
A="${BASE},WARPINDEX_CUDA_ARCH=80,WARPINDEX_BUILD_DIR=${C9}/build/c9-sm80"
submit() {
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C9}/warpindex-${name}-%j.out"
             --chdir="${C9}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
[[ -f "${DATA}/yfcc100M/GT.public.ibin" ]] || \
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download_yfcc.sh || echo "WARNING: YFCC download failed"
CA=$(submit c9-corr-a100 --gres=gpu:a100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
     --export="${A},WARPINDEX_REBUILD=1" "${C9}/scripts/pace/run_correctness.slurm")
SY=$(submit c9-tags-synth-a100 "--dependency=afterok:${CA}" --gres=gpu:a100:1 --cpus-per-task=16 --mem=96G -t 03:00:00 \
     --export="${A},WARPINDEX_EXPERIMENTS=exp_tags:--dataset synthetic --base sift-128-euclidean" \
     "${C9}/scripts/pace/run_experiment.slurm")
YF=$(submit c9-tags-yfcc-a100 "--dependency=afterok:${CA}" --gres=gpu:a100:1 --cpus-per-task=16 --mem=160G -t 03:00:00 \
     --export="${A},WARPINDEX_EXPERIMENTS=exp_tags:--dataset yfcc-10M --max-queries 10000 --nlist 16384 --cuvs-max-queries 2000 --methods warpindex-planner+warpindex-aware+warpindex-unaware+warpindex-exact+cuvs" \
     "${C9}/scripts/pace/run_experiment.slurm")
JOBS="${SY} ${YF}"
[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 9 submitted from ${C9}.
  check job ${CA} (A100) -> ${JOBS}
  If ${CA} fails: scancel ${JOBS}   (and paste: tail -40 ${C9}/warpindex-c9-corr-a100-${CA}.out)
MSG
cat <<MSG
When squeue is empty, pack and copy results:
  bash ${C9}/scripts/pace/collect_results.sh
  (then scp the archive to your Mac and tell Claude "copied")
MSG
