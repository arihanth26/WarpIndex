#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# One-time, on the PACE login node (it has network): adds NVIDIA cuVS and CuPy
# to the campaign venv for the Phase 12 baselines (cuvs-ivf-flat,
# cuvs-brute-force). If this fails, exp_tags records those methods as skipped.
#   bash scripts/pace/install_cuvs.sh
set -euo pipefail
VENV="${CAMPAIGN_VENV:-$HOME/scratch/WarpIndex/.venv311}"
module load python/3.11.9 cuda/12.6.1 2>/dev/null || true
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
pip install --extra-index-url=https://pypi.nvidia.com "cuvs-cu12" "cupy-cuda12x"
python - <<'PY'
import cupy, cuvs
from cuvs.neighbors import ivf_flat, brute_force, filters  # noqa: F401
print("cuvs", cuvs.__version__, "cupy", cupy.__version__)
PY
