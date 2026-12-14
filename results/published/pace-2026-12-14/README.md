# PACE ICE results, 2026-12-14

| Folder | Job | Hardware | What |
|---|---|---|---|
| `campaign4-scale-any/warpindex-c4-scale-any-7731156` | multi-GPU scaling, commit 509c9b9 | 4x L40S | sharded/replicated exact search, n = 16M, with host merge time |
| `campaign5/warpindex-c5-corr-a100-7749839` | correctness, commit 9c90609 | A100 | all tests incl. GEMM scoring and in-scan IVF selection |
| `campaign5/warpindex-c5-faiss-a100-7749840` | exp_ivf, commit 9c90609 | A100 | WarpIndex flat (tiled/gemm/gemm_tf32), IVF-Flat (in-scan/two-pass/fp16) vs FAISS GPU; synthetic + SIFT1M |
| `campaign5/warpindex-c5-profile-a100-7749841` | Nsight Systems, commit 9c90609 | A100 | kernel/API/copy summaries (CSV) per variant, WarpIndex vs FAISS |
| `campaign6/warpindex-c6-corr-a100-7750377` | correctness, commit 02735ed | A100 | all tests incl. pruned top-k equality |
| `campaign6/warpindex-c6-faiss-a100-7750378` | exp_ivf, commit 02735ed | A100 | scratch reuse + pruned top-k; flat auto/unpruned/gemm/gemm_tf32, IVF vs FAISS GPU |
| `campaign5/failed-before-fix/warpindex-c5-corr-a100-7733710` | correctness, commit b2cc66a | A100 | failed: GEMM kernels rejected by config validation; cuBLAS clash with faiss in Python |

Summary tables: `docs/experiments/RESULTS_2026-12.md` (campaign 5 section).
