#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Optional campaign 4: WarpIndex vs FAISS *GPU* on an A100.
# The pip faiss-gpu-cu12 wheel has no sm_90 kernels ("CUDA error 209: no
# kernel image is available"), so FAISS GPU cannot run on H100; it does ship
# sm_80. One job: build WarpIndex for sm_80, probe FAISS, then exp_ivf with
# all methods (WarpIndex + FAISS GPU) on synthetic and SIFT1M.
#
#   bash ~/scratch/WarpIndex/scripts/pace/submit_campaign4.sh
set -euo pipefail
C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C2="${CAMPAIGN_C2:-$HOME/scratch/WarpIndex-c2}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
if squeue -u "$USER" -h -o "%j" | grep -q "warpindex-c3-"; then echo "ERROR: campaign-3 jobs still queued" >&2; exit 1; fi
git -C "${C2}" fetch -q origin && git -C "${C2}" checkout -q main && git -C "${C2}" reset -q --hard origin/main
cd "${C2}"
ENV="ALL,WARPINDEX_ROOT=${C2},WARPINDEX_CUDA_MODULE=cuda/12.6.1,WARPINDEX_EXTRA_MODULES=python/3.11.9,WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA},WARPINDEX_CUDA_ARCH=80,WARPINDEX_BUILD_DIR=${C2}/build/c4-sm80,WARPINDEX_REBUILD=1"
EXPS='exp_faiss_probe;exp_ivf;exp_ivf:--dataset sift-128-euclidean'
id=$(sbatch --parsable -p ice-gpu -J warpindex-c4-a100 -o "${C2}/warpindex-c4-a100-%j.out" --chdir="${C2}" \
     --gres=gpu:a100:1 --cpus-per-task=16 --mem=96G -t 02:00:00 \
     --export="${ENV},WARPINDEX_EXPERIMENTS=${EXPS}" "${C2}/scripts/pace/run_experiment.slurm")
echo "submitted c4-a100: ${id} (commit $(git rev-parse --short HEAD))"
echo "When it finishes: bash ${C2}/scripts/pace/collect_results.sh, then scp as before."
