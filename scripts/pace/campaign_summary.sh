#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Print the campaign summary (see campaign_summary.py). Run from the repo root.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python3 "${R}/scripts/pace/campaign_summary.py" "${1:-${R}/results/pace}"
