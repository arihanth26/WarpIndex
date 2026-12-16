# PACE ICE results, 2026-12-15 (campaign 8, Phase 12: tag-filtered search)

| Folder | Job | Hardware | What |
|---|---|---|---|
| `campaign8/warpindex-c8-corr-a100-7754300` | correctness, commit e5a6d9b | A100 | all tests incl. tag-filter tests |
| `campaign8/warpindex-c8-tags-synth-a100-7754301` | exp_tags, SIFT1M + synthetic tags (indep / corr / anti) | A100 | planner, aware, unaware, exact, post-filter, cuVS IVF-Flat / brute force |
| `campaign8/warpindex-c8-tags-yfcc-a100-7754302` | exp_tags, YFCC-10M, 10K public queries | A100 | **TIMEOUT at 5 h** in the post-filter baseline; 184 configurations recorded (no cuVS) |
