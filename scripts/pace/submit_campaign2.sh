#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Campaign 2: Phases 1 (FP16), 2 (IVF-PQ), 3 (out-of-core), 4 (caching),
# 5 (adaptive), 6 (filters), 7 (replication), 8 (service/RAG), 9 (real data),
# 10 (paper figures). YOU run this on a PACE login node:
#
#   bash ~/scratch/WarpIndex/scripts/pace/submit_campaign2.sh [--dry-run] [--no-download] [--with-gist]
#
# It works in its own checkout, ~/scratch/WarpIndex-c2 (created or updated
# from origin/main), so jobs of the first campaign in ~/scratch/WarpIndex are
# never affected. It reuses that campaign's Python venv (.venv311).
#
# Before submitting (login node): pip install h5py matplotlib (+ FAISS if
# missing) into the venv, and download SIFT1M and GloVe-100 (~1 GB; GIST1M
# ~3.6 GB with --with-gist) into ~/scratch/warpindex-data. Failures there are
# reported but not fatal (affected experiments are recorded as failed/skipped).
#
# Jobs (partition ice-gpu; H100 unless noted):
#   c2-corr-h100, c2-corr-v100   full CPU+CUDA tests incl. the new GPU suites
#   after c2-corr-h100 passes:
#     c2-ivf-synth   exp_ivf on 1M clustered synthetic (+FAISS)
#     c2-ivf-real    exp_ivf on SIFT1M, GloVe-100 (+GIST1M)
#     c2-adapt       exp_adaptive (synthetic + SIFT1M)
#     c2-filter      exp_filter (synthetic + SIFT1M)
#     c2-stream      exp_streaming (2M / 8M / 32M vectors; RAM + file tiers)
#     c2-cache       exp_cache (synthetic + SIFT1M)
#     c2-scale       exp_scaling on 4x H100 (shard vs replicate)
#     c2-serve       server + RAG demo smoke test, std profile on SIFT
#   after all of the above end (afterany):
#     c2-paper       scripts/paper/make_figures.py over both campaigns' results
set -euo pipefail

DRY=0
DOWNLOAD=1
GIST=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --no-download) DOWNLOAD=0 ;;
    --with-gist) GIST=1 ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done

C1="${CAMPAIGN_C1:-$HOME/scratch/WarpIndex}"
C2="${CAMPAIGN_C2:-$HOME/scratch/WarpIndex-c2}"
VENV="${CAMPAIGN_VENV:-${C1}/.venv311}"
DATA="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
PART="${CAMPAIGN_PARTITION:-ice-gpu}"
CUDA_MOD="${CAMPAIGN_CUDA_MODULE:-cuda/12.6.1}"
PY_MOD="${CAMPAIGN_PYTHON_MODULE:-python/3.11.9}"
ACCOUNT_ARGS=()
[[ -n "${CAMPAIGN_ACCOUNT:-}" ]] && ACCOUNT_ARGS=(-A "${CAMPAIGN_ACCOUNT}")

if [[ ! -d "${C2}/.git" ]]; then
  git clone "$(git -C "${C1}" remote get-url origin)" "${C2}"
fi
git -C "${C2}" fetch -q origin
git -C "${C2}" checkout -q main
git -C "${C2}" reset -q --hard origin/main   # campaign checkout: always exactly origin/main
echo "campaign-2 checkout ${C2} at $(git -C "${C2}" rev-parse --short HEAD) ($(git -C "${C2}" log -1 --format=%s))"
cd "${C2}"   # sbatch records this as SLURM_SUBMIT_DIR, so jobs use this checkout
[[ -x "${VENV}/bin/python" ]] || { echo "ERROR: venv ${VENV} missing (see scripts/pace/README.md)" >&2; exit 69; }

if [[ "${DRY}" == "0" ]]; then
  "${VENV}/bin/pip" install --quiet h5py matplotlib || echo "WARNING: h5py/matplotlib install failed"
  "${VENV}/bin/python" -c "import faiss" 2>/dev/null || "${VENV}/bin/pip" install --quiet faiss-gpu-cu12 || \
    "${VENV}/bin/pip" install --quiet faiss-cpu || echo "WARNING: faiss not installed"
  if [[ "${DOWNLOAD}" == "1" ]]; then
    sets=(sift-128-euclidean glove-100-angular)
    [[ "${GIST}" == "1" ]] && sets+=(gist-960-euclidean)
    WARPINDEX_DATA="${DATA}" bash "${C2}/scripts/datasets/download.sh" "${sets[@]}" || \
      echo "WARNING: dataset download failed; real-data experiments will record the error"
  fi
fi

ENV="ALL,WARPINDEX_ROOT=${C2},WARPINDEX_CUDA_MODULE=${CUDA_MOD},WARPINDEX_EXTRA_MODULES=${PY_MOD},WARPINDEX_VENV=${VENV},WARPINDEX_SKIP_PIP=1,WARPINDEX_PYTHON=1,WARPINDEX_DATA=${DATA}"
submit() {  # name, then sbatch args...
  local name="$1"; shift
  local cmd=(sbatch --parsable "${ACCOUNT_ARGS[@]}" -p "${PART}" -J "warpindex-${name}" -o "${C2}/warpindex-${name}-%j.out"
             --chdir="${C2}" "$@")
  if [[ "${DRY}" == "1" ]]; then echo "${cmd[*]}" >&2; echo "DRY_${name}"; else
    local id; id="$("${cmd[@]}")"; echo "submitted ${name}: ${id}" >&2; echo "${id}"; fi
}
B90="WARPINDEX_CUDA_ARCH=90,WARPINDEX_BUILD_DIR=${C2}/build/c2-sm90"
CORR=$(submit c2-corr-h100 --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G -t 02:00:00 \
       --export="${ENV},${B90},WARPINDEX_REBUILD=1" "${C2}/scripts/pace/run_correctness.slurm")
CORRV=$(submit c2-corr-v100 --gres=gpu:v100:1 --cpus-per-task=8 --mem=64G -t 02:00:00 \
       --export="${ENV},WARPINDEX_CUDA_ARCH=70,WARPINDEX_BUILD_DIR=${C2}/build/c2-sm70,WARPINDEX_REBUILD=1" \
       "${C2}/scripts/pace/run_correctness.slurm")
DEP="--dependency=afterok:${CORR}"
REAL="exp_ivf:--dataset sift-128-euclidean;exp_ivf:--dataset glove-100-angular"
[[ "${GIST}" == "1" ]] && REAL="${REAL};exp_ivf:--dataset gist-960-euclidean"
exp() {  # name, gres, mem, time, experiments
  submit "$1" "${DEP}" --gres="gpu:$2" --cpus-per-task=16 --mem="$3" -t "$4" \
    --export="${ENV},${B90},WARPINDEX_EXPERIMENTS=$5" "${C2}/scripts/pace/run_experiment.slurm"
}
J=()
J+=("$(exp c2-ivf-synth h100:1 96G 04:00:00 'exp_ivf')")
J+=("$(exp c2-ivf-real h100:1 128G 06:00:00 "${REAL}")")
J+=("$(exp c2-adapt h100:1 96G 03:00:00 'exp_adaptive;exp_adaptive:--dataset sift-128-euclidean')")
J+=("$(exp c2-filter h100:1 96G 03:00:00 'exp_filter;exp_filter:--dataset sift-128-euclidean')")
J+=("$(exp c2-stream h100:1 160G 04:00:00 'exp_streaming')")
J+=("$(exp c2-cache h100:1 96G 03:00:00 'exp_cache;exp_cache:--dataset sift-128-euclidean')")
J+=("$(exp c2-scale h100:4 128G 02:00:00 'exp_scaling:--n 16000000')")
J+=("$(submit c2-serve "${DEP}" --gres=gpu:h100:1 --cpus-per-task=8 --mem=64G -t 02:00:00 \
      --export="${ENV},${B90}" "${C2}/scripts/pace/run_service_smoke.slurm")")
ALL=$(IFS=:; echo "${J[*]}")
P=$(submit c2-paper --dependency="afterany:${ALL}" --gres=gpu:h100:1 --cpus-per-task=4 --mem=16G -t 00:30:00 \
    --export="${ENV},${B90},WARPINDEX_C1_RESULTS=${C1}/results/pace" "${C2}/scripts/pace/run_paper.slurm")

[[ "${DRY}" == "1" ]] && { echo "(dry run: nothing was submitted)"; exit 0; }
cat <<MSG

Campaign 2 submitted from ${C2}. Monitor:
  squeue -u \$USER -o "%.10i %.22j %.8T %.10M %.20R"
When everything has finished:
  bash ${C2}/scripts/pace/campaign_summary.sh --campaign2
If c2-corr-h100 (${CORR}) fails, cancel its dependents:
  scancel ${J[*]} ${P}
MSG
