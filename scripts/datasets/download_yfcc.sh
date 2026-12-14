#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#
# NeurIPS'23 Big-ANN filtered track (YFCC-10M, CC BY 4.0): 10M uint8 CLIP
# embeddings (d = 192), tags as a sparse matrix, 100K public queries with 1-2
# tags each, and their ground truth. About 2.5 GB in total.
#   WARPINDEX_DATA=~/scratch/warpindex-data bash scripts/datasets/download_yfcc.sh
set -euo pipefail
DIR="${WARPINDEX_DATA:-$HOME/scratch/warpindex-data}/yfcc100M"
URL="https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M"
mkdir -p "${DIR}"
for f in base.10M.u8bin base.metadata.10M.spmat query.public.100K.u8bin query.metadata.public.100K.spmat GT.public.ibin; do
  out="${DIR}/${f}"
  if [[ -s "${out}" ]]; then echo "have ${out}"; continue; fi
  echo "downloading ${URL}/${f}"
  curl -fL --retry 3 -o "${out}.part" "${URL}/${f}"
  mv "${out}.part" "${out}"
done
ls -lh "${DIR}"
