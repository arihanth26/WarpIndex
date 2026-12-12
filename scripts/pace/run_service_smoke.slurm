#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
#SBATCH --job-name=warpindex-serve
#SBATCH --output=warpindex-serve-%j.out
#
# Phase 8/9 smoke: REST service on the GPU (start, create, add, search, save,
# metrics, reload), the RAG demo over docs/, and the standard benchmark
# profile pointed at SIFT1M when it is available.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/pace/common.sh"
source "${WARPINDEX_ROOT}/scripts/pace/setup_environment.sh"
capture_environment
[[ -x "${WARPINDEX_BUILD_DIR}/tests/test_cuda_phases" ]] || run_logged build "${WARPINDEX_ROOT}/scripts/pace/build_cuda.sh"
cd "${WARPINDEX_ROOT}"
export PYTHONPATH="${WARPINDEX_ROOT}/python:${WARPINDEX_ROOT}"
status=0
run_logged service python - <<'PY' || status=1
import json, threading, urllib.request, numpy as np, tempfile
from warpindex import server
d = tempfile.mkdtemp()
s = server.serve(port=0, data_dir=d, device="cuda:0")
threading.Thread(target=s.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{s.server_address[1]}"
def call(m, p, b=None):
    r = urllib.request.Request(base + p, data=None if b is None else json.dumps(b).encode(), method=m)
    with urllib.request.urlopen(r) as f:
        t = f.read().decode(); return json.loads(t) if t.startswith("{") else t
x = np.random.default_rng(0).random((20000, 64), dtype=np.float32)
print(call("POST", "/collections", {"name": "g", "dimension": 64, "metric": "cosine", "device": "cuda:0"}))
print(call("POST", "/collections/g/add", {"vectors": x.tolist(), "ids": list(range(20000)), "labels": [i % 3 for i in range(20000)]}))
r = call("POST", "/collections/g/search", {"queries": x[:4].tolist(), "k": 5, "labels": [0]})
assert all(i % 3 == 0 for row in r["ids"] for i in row), r
print(call("POST", "/collections/g/save", {}))
print(call("GET", "/metrics")[:400])
svc = server.Service(d, "cuda:0"); assert len(svc.collections["g"].index) == 20000
print("service smoke OK")
PY
run_logged rag python examples/rag_demo.py --corpus docs --device cuda:0 --hashing --json \
  --query "How does the bitonic top-k selection work?" --query "What does the streaming index do?" || status=1
if python -c "from benchmarks.workloads import datasets; raise SystemExit(0 if datasets.available('sift-128-euclidean') else 1)"; then
  run_logged exp_sift_flat python -m benchmarks.experiments.exp_ivf --dataset sift-128-euclidean --device cuda:0 \
    --out "${WARPINDEX_JOB_DIR}/exp" --methods warpindex-flat,faiss-flat || status=1
fi
log "service smoke status: ${status}"
exit "${status}"
