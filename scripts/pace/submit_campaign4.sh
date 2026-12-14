#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 4: everything that still needs a GPU.
#   c4-corr-h100   rebuild (sm_90) + all tests, incl. the new GPU tests
#   c4-corr-a100   rebuild (sm_80) + all tests
#   after c4-corr-h100 passes (H100):
#     c4-bench-std   standard flat benchmark (batch-size-aware Top-K "auto")
#     c4-rerank      IVF-PQ with GPU reranking, SIFT1M + synthetic
#     c4-filter      filtered search with filter-aware IVF probing, SIFT1M + synthetic
#     c4-gpucache    real GPU list cache (lru / gdsf / static) vs resident, SIFT1M + synthetic
#     c4-scale       4x H100: shard vs replicate, with host-merge timing
#     c4-gist        GIST1M (960-d): exact, IVF-Flat, FP16, IVF-PQ
#   after c4-corr-a100 passes (A100; the pip FAISS GPU has no H100 kernels):
#     c4-faiss-a100  FAISS probe + WarpIndex vs FAISS GPU, synthetic + SIFT1M
# Runs in ~/scratch/WarpIndex-c2 (reset to origin/main). Downloads GIST1M
# (~3.6 GB) first unless --no-gist. Results: results/pace/ of that checkout.
#
#   cd ~/scratch/WarpIndex && git pull -q && bash scripts/pace/submit_campaign4.sh [--dry-run] [--no-gist]
#
# --gpucache-only: re-run just the GPU list cache (c4b-corr-h100, then
# c4b-gpucache) in its own build tree (build/c4b-sm90), so jobs still queued
# from the full campaign keep their build tree.
#
# --scale-any: re-run the multi-GPU scaling job on any node with
# ${SCALE_GPUS:-4} GPUs of one type (H100s are hard to get). It builds in its
# own tree for whatever GPU it lands on (arch detected with nvidia-smi).
set -euo pipefail
DRY=0
GIST=1
ONLY_CACHE=0
SCALE_ANY=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --no-gist) GIST=0 ;;
    --gpucache-only) ONLY_CACHE=1; GIST=0 ;;
    --scale-any) SCALE_ANY=1; GIST=0 ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C2="${CAMPAIGN_C2:-$HOME/scratch/WarpIndex-c2}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")
if squeue -u "$USER" -h -o "%j" | grep -qE "warpindex-c[23]-"; then
  echo "ERROR: earlier campaign jobs are still queued; wait until they finish." >&2
  exit 1
fi
git -C "${C2}" fetch -q origin
git -C "${C2}" checkout -q main
git -C "${C2}" reset -q --hard origin/main
cd "${C2}"
echo "campaign-4 checkout ${C2} at $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
if [[ "${GIST}" == "1" && "${DRY}" == "0" ]]; then
  WARPINDEX_DATA="${DATA}" bash scripts/datasets/download.sh gist-960-euclidean || echo "WARNING: GIST download failed"
fi
BASE="ALL,WARPINDEX_ROOT=${C2},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA}"
H="${BASE},WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=${C2}/build/c4-sm90"
A="${BASE},WARPINDEX_CUDA_ARCH=80,WARPINDEX_BUILD_DIR=${C2}/build/c4-sm80"
submit() {
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C2}/warpindex-${name}-%j.out"
             --chdir="${C2}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
if [[ "${SCALE_ANY}" == "1" ]]; then
  G="${SCALE_GPUS:-4}"
  SA="${BASE},WARPINDEX_BUILD_DIR=${C2}/build/c4-scale-any,WARPINDEX_REBUILD=1"
  SJ=$(submit c4-scale-any --gres="gpu:${G}" --cpus-per-task=16 --mem=128G -t 01:00:00 \
       --export="${SA},WARPINDEX_EXPERIMENTS=exp_scaling:--n 16000000" "${C2}/scripts/pace/run_experiment.slurm")
  [[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
  echo
  echo "Scaling job submitted: ${SJ} (${G} GPUs, any type)."
  exit 0
fi
if [[ "${ONLY_CACHE}" == "1" ]]; then
  HB="${BASE},WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=${C2}/build/c4b-sm90"
  CB=$(submit c4b-corr-h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
       --export="${HB},WARPINDEX_REBUILD=1" "${C2}/scripts/pace/run_correctness.slurm")
  GB=$(submit c4b-gpucache "--dependency=afterok:${CB}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G -t 01:00:00 \
       --export="${HB},WARPINDEX_EXPERIMENTS=exp_gpu_cache;exp_gpu_cache:--dataset sift-128-euclidean" \
       "${C2}/scripts/pace/run_experiment.slurm")
  [[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
  echo
  echo "GPU-cache re-run submitted: ${CB} (check) -> ${GB} (experiment). If ${CB} fails: scancel ${GB}"
  exit 0
fi
CH=$(submit c4-corr-h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
     --export="${H},WARPINDEX_REBUILD=1" "${C2}/scripts/pace/run_correctness.slurm")
CA=$(submit c4-corr-a100 --gres=gpu:a100:1 --cpus-per-task=8 --mem=48G -t 01:00:00 \
     --export="${A},WARPINDEX_REBUILD=1" "${C2}/scripts/pace/run_correctness.slurm")
exp() {  # name, dep, env, gres, cpus, mem, time, experiments
  submit "$1" "--dependency=afterok:$2" --gres="gpu:$4" --cpus-per-task="$5" --mem="$6" -t "$7" \
    --export="$3,WARPINDEX_EXPERIMENTS=$8" "${C2}/scripts/pace/run_experiment.slurm"
}
J=()
J+=("$(submit c4-bench-std "--dependency=afterok:${CH}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 02:00:00 \
      --export="${H},WARPINDEX_PROFILE=standard,WARPINDEX_BACKENDS=numpy-flat+warpindex-flat-cuda+warpindex-flat-cuda-fused+warpindex-flat-cuda-bitonic+warpindex-flat-cuda-sort+warpindex-flat-cuda-naive-sort" \
      "${C2}/scripts/pace/run_single_gpu.slurm")")
J+=("$(exp c4-rerank "${CH}" "${H}" h100:1 16 96G 01:30:00 'exp_ivf:--methods warpindex-ivf-pq;exp_ivf:--methods warpindex-ivf-pq --dataset sift-128-euclidean')")
J+=("$(exp c4-filter "${CH}" "${H}" h100:1 16 96G 01:30:00 'exp_filter;exp_filter:--dataset sift-128-euclidean')")
J+=("$(exp c4-gpucache "${CH}" "${H}" h100:1 16 128G 02:00:00 'exp_gpu_cache;exp_gpu_cache:--dataset sift-128-euclidean')")
J+=("$(exp c4-scale "${CH}" "${H}" h100:4 16 128G 01:00:00 'exp_scaling:--n 16000000')")
J+=("$(exp c4-gist "${CH}" "${H}" h100:1 16 128G 02:00:00 'exp_ivf:--dataset gist-960-euclidean --methods warpindex --nq 1000')")
J+=("$(exp c4-faiss-a100 "${CA}" "${A}" a100:1 16 96G 02:00:00 'exp_faiss_probe;exp_ivf;exp_ivf:--dataset sift-128-euclidean')")
[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 4 submitted from ${C2}. When squeue is empty, pack and copy results as before:
  bash ${C2}/scripts/pace/collect_results.sh
  (then scp the archive to your Mac and tell Claude "copied")
If c4-corr-h100 (${CH}) fails, cancel the H100 jobs:  scancel ${J[*]:0:6}
If c4-corr-a100 (${CA}) fails, cancel:               scancel ${J[6]}
MSG
