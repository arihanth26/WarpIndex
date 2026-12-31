# PACE ICE results, 2026-12-31 (campaigns 9 and 10, Phase 12)

## Campaign 9

Commit fa0626a: cost-based planner (default), sum-of-min AND estimate, exact
path split over several blocks. All tests pass (`warpindex-c9-corr-a100-7779769`).

| Folder | What |
|---|---|
| `campaign9/warpindex-c9-tags-synth-a100-7779770` | exp_tags, SIFT1M + synthetic tags (indep / corr / anti), all methods |
| `campaign9/warpindex-c9-tags-yfcc-a100-7779771` | exp_tags, YFCC-10M, 10K queries; cuVS on the first 2,000 |

**Recall is valid; WarpIndex IVF QPS is not representative.** The AND match
estimate ran on the host for every multi-tag query in every planner mode
(about 0.1 ms per query on YFCC), slowing all IVF variants, including the
unaware baseline (YFCC nprobe 1: 156k QPS in campaign 8, 9.2k here). The exact
path and cuVS, which do not use it, kept their campaign-8 speeds. Fixed after
this run (estimate only in the fixed-threshold mode, with early exit) and
re-measured in campaign 10.

## Campaign 10 (Phase 12 round 3, final)

Commit 489b9d1: the AND estimate runs only in the fixed-threshold planner, with
early exit. All tests pass (`campaign10/warpindex-c10-corr-a100-8137549`). These
are the numbers used in `docs/paper/filtered` and
`docs/experiments/RESULTS_2026-12.md` (Phase 12).

| Folder | What |
|---|---|
| `campaign10/warpindex-c10-tags-synth-a100-8137550` | exp_tags, SIFT1M + synthetic tags (indep / corr / anti), all methods |
| `campaign10/warpindex-c10-tags-yfcc-a100-8137551` | exp_tags, YFCC-10M, 10K queries; cuVS on the first 2,000 |
