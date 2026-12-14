#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 7 (Phase 11, third round): topk="auto" = pruned bitonic selection
# (the fused kernel is explicit-only). Expected to lift exact search and the
# IVF coarse search (4096 centroids), which auto used to run on the fused
# kernel. Compares warpindex-flat (auto) / -unpruned / -fused / -gemm[-tf32]
# and IVF-Flat against FAISS GPU; no profiling job.
#
#   cd ~/scratch/WarpIndex && git pull -q && bash scripts/pace/submit_campaign5.sh [--dry-run] [--with-h100]
#
# Jobs (A100 unless noted):
#   c7-corr-a100     build sm_80 + all C++/CUDA/Python tests (incl. GEMM and in-scan tests)
#   c7-faiss-a100    exp_ivf: WarpIndex flat (tiled/gemm/gemm_tf32), IVF-Flat (in-scan,
#                    two-pass, fp16) vs FAISS GPU flat and IVF-Flat; synthetic + SIFT1M
#   --with-h100:     c7-corr-h100, then c7-h100 (the same WarpIndex methods on SIFT1M, no FAISS)
#
# Uses its own checkout (~/scratch/WarpIndex-c7) so jobs still queued from
# earlier campaigns keep their source tree.
set -euo pipefail
DRY=0
H100=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --with-h100) H100=1 ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C7="${CAMPAIGN_C7:-$HOME/scratch/WarpIndex-c7}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")

if [[ "${DRY}" == "0" ]] && squeue -u "$USER" -h -o "%j" | grep -q "warpindex-c7-"; then
  echo "ERROR: campaign-7 jobs are already queued; wait or scancel them first." >&2
  exit 1
fi
if [[ ! -d "${C7}/.git" ]]; then
  git clone -q "$(git -C "${C1}" remote get-url origin)" "${C7}"
fi
git -C "${C7}" fetch -q origin
git -C "${C7}" checkout -q main
git -C "${C7}" reset -q --hard origin/main
cd "${C7}"
echo "campaign-7 checkout ${C7} at $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
[[ -f "${DATA}/sift-128-euclidean.hdf5" ]] || \
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download.sh sift-128-euclidean || echo "WARNING: SIFT download failed"

BASE="ALL,WARPINDEX_ROOT=${C7},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA}"
A="${BASE},WARPINDEX_CUDA_ARCH=80,WARPINDEX_BUILD_DIR=${C7}/build/c7-sm80"
H="${BASE},WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=${C7}/build/c7-sm90"
submit() {
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C7}/warpindex-${name}-%j.out"
             --chdir="${C7}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
METHODS="warpindex-flat+warpindex-ivf-flat+faiss-flat+faiss-ivf-flat"  # warpindex-flat also selects -unpruned, -gemm  # "+": sbatch --export splits on commas

CA=$(submit c7-corr-a100 --gres=gpu:a100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
     --export="${A},WARPINDEX_REBUILD=1" "${C7}/scripts/pace/run_correctness.slurm")
FA=$(submit c7-faiss-a100 "--dependency=afterok:${CA}" --gres=gpu:a100:1 --cpus-per-task=16 --mem=96G -t 02:00:00 \
     --export="${A},WARPINDEX_EXPERIMENTS=exp_ivf:--methods ${METHODS};exp_ivf:--methods ${METHODS} --dataset sift-128-euclidean" \
     "${C7}/scripts/pace/run_experiment.slurm")
JOBS="${FA}"
if [[ "${H100}" == "1" ]]; then
  CH=$(submit c7-corr-h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
       --export="${H},WARPINDEX_REBUILD=1" "${C7}/scripts/pace/run_correctness.slurm")
  HX=$(submit c7-h100 "--dependency=afterok:${CH}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 01:30:00 \
       --export="${H},WARPINDEX_EXPERIMENTS=exp_ivf:--methods warpindex-flat+warpindex-ivf-flat --dataset sift-128-euclidean" \
       "${C7}/scripts/pace/run_experiment.slurm")
fi
[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 7 submitted from ${C7}.
  check job ${CA} (A100) -> ${JOBS}
  If ${CA} fails: scancel ${JOBS}   (and paste: tail -40 ${C7}/warpindex-c7-corr-a100-${CA}.out)
MSG
[[ "${H100}" == "1" ]] && echo "  H100: ${CH} -> ${HX}. If ${CH} fails: scancel ${HX}"
cat <<MSG
When squeue is empty, pack and copy results:
  bash ${C7}/scripts/pace/collect_results.sh
  (then scp the archive to your Mac and tell Claude "copied")
MSG
