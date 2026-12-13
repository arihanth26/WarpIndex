#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 3: re-runs what campaign 2 could not measure correctly.
#   * c3-corr-h100   rebuild + full tests (Top-K "auto" now = bitonic)
#   after it passes:
#   * c3-bench-std   standard flat benchmark, all WarpIndex variants + NumPy +
#                    FAISS CPU (FAISS GPU crashed inside faiss in campaign 1)
#   * c3-cache       redesigned Phase 4 study (list-level skew, small batches)
#   * c3-faiss-cpu   FAISS probe + FAISS CPU baselines on synthetic/SIFT/GloVe
#   * c3-faiss-gpu   FAISS GPU baselines (separate job: a faiss abort cannot
#                    affect anything else)
# Runs in the campaign-2 checkout (~/scratch/WarpIndex-c2, reset to
# origin/main); all campaign-2 jobs have finished. Short time limits so the
# jobs can backfill on the busy H100 nodes; experiments checkpoint results.
#
#   bash ~/scratch/WarpIndex/scripts/pace/submit_campaign3.sh [--dry-run]
set -euo pipefail
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C2="${CAMPAIGN_C2:-$HOME/scratch/WarpIndex-c2}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")
if squeue -u "$USER" -h -o "%j" | grep -q "warpindex-c2-"; then
  echo "ERROR: campaign-2 jobs are still queued; wait until they finish." >&2
  exit 1
fi
git -C "${C2}" fetch -q origin
git -C "${C2}" checkout -q main
git -C "${C2}" reset -q --hard origin/main
cd "${C2}"
echo "campaign-3 checkout ${C2} at $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
ENV="ALL,WARPINDEX_ROOT=${C2},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA},WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=${C2}/build/c3-sm90"
submit() {
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C2}/warpindex-${name}-%j.out"
             --chdir="${C2}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
CORR=$(submit c3-corr-h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
       --export="${ENV},WARPINDEX_REBUILD=1" "${C2}/scripts/pace/run_correctness.slurm")
DEP="--dependency=afterok:${CORR}"
BACKENDS="numpy-flat+warpindex-flat-cuda+warpindex-flat-cuda-fused+warpindex-flat-cuda-bitonic+warpindex-flat-cuda-sort+warpindex-flat-cuda-naive-sort+faiss-flat-cpu"
J=()
J+=("$(submit c3-bench-std "${DEP}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 02:00:00 \
      --export="${ENV},WARPINDEX_PROFILE=standard,WARPINDEX_BACKENDS=${BACKENDS}" "${C2}/scripts/pace/run_single_gpu.slurm")")
exp() {  # name, cpus, mem, time, experiments
  submit "$1" "${DEP}" --gres=gpu:h100:1 --cpus-per-task="$2" --mem="$3" -t "$4" \
    --export="${ENV},WARPINDEX_EXPERIMENTS=$5" "${C2}/scripts/pace/run_experiment.slurm"
}
J+=("$(exp c3-cache 8 64G 01:00:00 'exp_cache;exp_cache:--dataset sift-128-euclidean')")
J+=("$(exp c3-faiss-cpu 24 96G 02:00:00 'exp_faiss_probe;exp_ivf:--methods faiss --device cpu;exp_ivf:--methods faiss --device cpu --dataset sift-128-euclidean;exp_ivf:--methods faiss --device cpu --dataset glove-100-angular')")
J+=("$(exp c3-faiss-gpu 8 96G 01:00:00 'exp_ivf:--methods faiss;exp_ivf:--methods faiss --dataset sift-128-euclidean;exp_ivf:--methods faiss --dataset glove-100-angular')")
[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 3 submitted from ${C2}. When squeue is empty, pack and copy results as before:
  bash ${C2}/scripts/pace/collect_results.sh
If c3-corr-h100 (${CORR}) fails:  scancel ${J[*]}
MSG
