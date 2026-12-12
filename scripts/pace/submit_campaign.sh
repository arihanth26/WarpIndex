#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Submit the full validation + measurement campaign in one go. YOU run this on a
# PACE ICE login node, from the repository root, after `git pull`:
#
#   cd ~/scratch/WarpIndex && git pull && bash scripts/pace/submit_campaign.sh
#   bash scripts/pace/submit_campaign.sh --dry-run    # print the sbatch commands only
#
# What it submits (partition ice-gpu, modules cuda/12.6.1 + python/3.11.9):
#   corr-<gpu>   correctness (ctest cpu+cuda, pytest) on h100, v100, a100, l40s,
#                each with its own build directory (build/camp-sm<arch>)
#   after H100 correctness passes (afterok):
#     profile    nsys/ncu over Top-K variants tiled:fused tiled:bitonic tiled:sort naive:sort
#     bench-std  standard profile (all flat variants, numpy, FAISS if installed)
#     bench-ivf  IVF profile (nprobe sweep, Pareto data)
#     multi2     2x H100: per-GPU checks, sharded test, scaling G=1,2
#     multi4     4x H100: scaling G=1,2,4 (may queue longer)
#
# Before submitting it optionally installs FAISS into the venv (non-fatal;
# skip with --no-faiss). Results land in results/pace/<job-name>-<id>/.
# Settings can be overridden through the environment (see the defaults below).
set -euo pipefail

DRY=0
FAISS=1
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --no-faiss) FAISS=0 ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done

R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${R}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
CUDA_MOD="${CAMPAIGN_CUDA_MODULE:-cuda/12.6.1}"
PY_MOD="${CAMPAIGN_PYTHON_MODULE:-python/3.11.9}"
VENV="${CAMPAIGN_VENV:-${R}/.venv311}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "WARNING: tracked files are modified; results will be marked git_dirty." >&2
fi
echo "commit: $(git rev-parse --short HEAD)  ($(git log -1 --format=%s))"

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "ERROR: venv ${VENV} not found. Create it once:" >&2
  echo "  module load ${PY_MOD} && python3 -m venv ${VENV} && ${VENV}/bin/pip install numpy pyyaml pytest pybind11 scikit-build-core psutil ninja" >&2
  exit 69
fi
if [[ "${FAISS}" == "1" && "${DRY}" == "0" ]]; then
  if "${VENV}/bin/python" -c "import faiss" 2>/dev/null; then
    echo "faiss: already installed"
  else
    echo "faiss: installing faiss-gpu-cu12 (falls back to faiss-cpu; failure is not fatal)"
    "${VENV}/bin/pip" install --quiet faiss-gpu-cu12 || "${VENV}/bin/pip" install --quiet faiss-cpu || \
      echo "faiss: not installed; FAISS backends will be recorded as unavailable"
  fi
fi

env_for() {  # $1 = SM arch
  echo "ALL,WARPINDEX_CUDA_MODULE=${CUDA_MOD},WARPINDEX_EXTRA_MODULES=${PY_MOD},WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_CUDA_ARCH=$1,WARPINDEX_BUILD_DIR=${R}/build/camp-sm$1"
}

submit() {  # name, then sbatch args...
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" \
             -o "warpindex-${name}-%j.out" "$@")
  if [[ "${DRY}" == "1" ]]; then
    echo "${cmd[*]}" >&2
    echo "DRY_${name}"
  else
    local id
    id="$("${cmd[@]}")"
    echo "submitted ${name}: ${id}" >&2
    echo "${id}"
  fi
}

declare -A ARCH=([h100]=90 [v100]=70 [a100]=80 [l40s]=89)
declare -A CORR
for g in h100 v100 a100 l40s; do
  CORR[$g]="$(submit "corr-${g}" --gres="gpu:${g}:1" --cpus-per-task=8 --mem=48G -t 01:30:00 \
              --export="$(env_for "${ARCH[$g]}"),WARPINDEX_REBUILD=1" scripts/pace/run_correctness.slurm)"
done

DEP="--dependency=afterok:${CORR[h100]}"
E90="$(env_for 90)"
P="$(submit profile "${DEP}" --gres=gpu:h100:1 --cpus-per-task=8 --mem=48G -t 01:30:00 \
     --export="${E90},WARPINDEX_PROFILE_VARIANTS=tiled:fused+tiled:bitonic+tiled:sort+naive:sort" \
     scripts/pace/run_profiling.slurm)"
S="$(submit bench-std "${DEP}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 04:00:00 \
     --export="${E90},WARPINDEX_PROFILE=standard" scripts/pace/run_single_gpu.slurm)"
I="$(submit bench-ivf "${DEP}" --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G -t 04:00:00 \
     --export="${E90},WARPINDEX_PROFILE=ivf" scripts/pace/run_single_gpu.slurm)"
M2="$(submit multi2 "${DEP}" --gres=gpu:h100:2 --cpus-per-task=16 --mem=96G -t 01:30:00 \
      --export="${E90}" scripts/pace/run_multi_gpu.slurm)"
M4="$(submit multi4 "${DEP}" --gres=gpu:h100:4 --cpus-per-task=16 --mem=128G -t 01:30:00 \
      --export="${E90}" scripts/pace/run_multi_gpu.slurm)"

[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

All jobs submitted. Monitor with:
  squeue -u \$USER -o "%.10i %.22j %.8T %.10M %.20R"
  sacct -j ${CORR[h100]},${CORR[v100]},${CORR[a100]},${CORR[l40s]},${P},${S},${I},${M2},${M4} --format=JobID,JobName%22,State,Elapsed,ExitCode
When they finish, print the summary to paste back:
  bash scripts/pace/campaign_summary.sh
If the H100 correctness job fails, its dependents stay pending with reason
DependencyNeverSatisfied: cancel them with  scancel ${P} ${S} ${I} ${M2} ${M4}
MSG
