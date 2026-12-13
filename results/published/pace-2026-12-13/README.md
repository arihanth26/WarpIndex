# PACE ICE results, campaigns 1 and 2 (2026-12-12/13)

Packed on PACE by `scripts/pace/collect_results.sh`; unmodified except for
`recovered/` (added). Commits: see `COMMITS.txt`. Raw profiler reports
(`*.nsys-rep`, `*.ncu-rep`) were not copied (`SKIPPED.txt`).

* `campaign1/`: correctness on H100, V100, A100, L40S; Nsight profile of the
  four Top-K variants; 2- and 4-GPU sharding checks and scaling;
  `bench-std` / `bench-ivf` aborted inside FAISS GPU (re-run in campaign 3).
* `campaign2/`: correctness (H100, V100) and the Phase 1-9 experiments.
* `recovered/`: in campaign 2, runs of one experiment on several datasets
  wrote to the same file name, so the last dataset overwrote the others
  (fixed afterwards). Every record had also been printed as one JSON line to
  the job logs; `recovered/<experiment>-<dataset>.json` rebuilds each run from
  those lines (floats rounded to 4 decimals). Use these files, not
  `campaign2/*/exp/exp_*.json`, for per-dataset results.
* `SUMMARY-campaign*.txt`: the campaign summaries printed on PACE.

Interpretation: `docs/experiments/RESULTS_2026-12.md`.
