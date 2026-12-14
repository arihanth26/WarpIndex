# Campaign 4 (PACE ICE, 2026-12-13)

Commit 75f9030. H100 (sm_90) unless noted; A100 for `corr-a100` and `faiss-a100`.

| Folder | Job | What |
|---|---|---|
| `warpindex-c4-corr-h100-7727970`, `warpindex-c4-corr-a100-7727971` | correctness | all C++ / CUDA / Python tests |
| `warpindex-c4-bench-std-7727972` | standard flat benchmark | Top-K methods incl. batch-aware auto |
| `warpindex-c4-rerank-7727973` | IVF-PQ GPU rerank | SIFT1M + synthetic |
| `warpindex-c4-filter-7727974` | filter-aware IVF | SIFT1M + synthetic |
| `superseded-gpucache-pagewise-7727975` | GPU list cache, first version (page-wise copies) | superseded by c4b |
| `warpindex-c4b-corr-h100-7729814` | correctness, commit 330e206 | all tests |
| `warpindex-c4b-gpucache-7729815` | GPU list cache, batched copies | SIFT1M + synthetic |
| `warpindex-c4-faiss-a100-7727978` | WarpIndex vs FAISS GPU (A100) | FAISS probe, synthetic + SIFT1M |
| `warpindex-c4-gist-7727977` | GIST1M 960-d | exact, IVF-Flat, FP16, IVF-PQ |
| `failed-before-fix/warpindex-c4-corr-h100-7727903` | correctness, earlier commit | failed GPU-cache test (fixed-slot cache) |
| `slurm-out/` | SLURM .out logs of the above | |

Pending at the time of writing: `c4-scale` (4x H100).
Summary tables: `docs/experiments/RESULTS_2026-12.md`.
