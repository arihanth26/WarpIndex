#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# Download ann-benchmarks datasets (HDF5) into $WARPINDEX_DATA
# (default ~/scratch/warpindex-data). Run on a login node, you choose the sets:
#
#   bash scripts/datasets/download.sh                       # sift + glove (~1 GB)
#   bash scripts/datasets/download.sh gist-960-euclidean    # ~3.6 GB
#
# Existing complete files are kept. Needs curl or wget.
set -euo pipefail
DIR="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}"
mkdir -p "${DIR}"
SETS=("$@")
[[ ${#SETS[@]} -eq 0 ]] && SETS=(sift-128-euclidean glove-100-angular)
for s in "${SETS[@]}"; do
  out="${DIR}/${s}.hdf5"
  if [[ -s "${out}" ]]; then echo "have ${out}"; continue; fi
  url="http://ann-benchmarks.com/${s}.hdf5"
  echo "downloading ${url} -> ${out}"
  if command -v curl >/dev/null; then curl -fL --retry 3 -o "${out}.part" "${url}"; else wget -O "${out}.part" "${url}"; fi
  mv "${out}.part" "${out}"
done
ls -lh "${DIR}"
