# Benchmark methodology

> No experiments have been run yet. This document defines how they will be run.

## Principles

1. **Correctness before speed.** A configuration is benchmarked only after its backend has
   passed the correctness suite on the same commit and GPU type
   (`scripts/pace/run_correctness.slurm`).
2. **Equal work for every system.** Same data, queries, `k`, batch size, metric, precision,
   GPU model, driver and CUDA version, and the same host-to-device boundary (see
   [BASELINE_MATRIX.md](BASELINE_MATRIX.md)).
3. **No silent substitution.** A missing or failing backend is recorded as `unavailable`
   or `failed`, with the reason.
4. **Everything recorded.** Every record carries the git commit, dirty flag, hardware,
   software versions, dataset parameters and seeds.
5. **No illustrative numbers.** Reports show measured records only. With none, they say so.

## Procedure (per backend × workload × metric)

1. Generate or load the data deterministically (seeded). Record the dataset metadata.
2. Build the index; time `build()` (wall clock).
3. For each (`k`, `batch_size`):
   1. Warm-up: `warmup_iterations` untimed batches (JIT, caches, clocks, allocator).
   2. Measured loop: `repetitions` passes over all `num_queries` queries in batches. Each
      batch is timed end to end. QPS = queries ÷ loop wall time.
   3. CUDA backends: a separate pass with CUDA-event phase timings (it synchronises, so it
      is kept out of the latency numbers).
   4. Recall@k on `recall_queries` queries against the float64 oracle.
4. Write JSON (full record) and CSV (flattened) to `results/raw/<run_id>.*`.

## Profiles

Profiles are explicit lists of sweeps. The full parameter space
(`benchmarks/configs/parameter_space.yaml`, 720 combinations per backend up to 10M × 1536)
is never expanded automatically.

| Profile | Scale | Purpose | Guard |
|---|---|---|---|
| `smoke` | 10k × 128, 3 metrics, batch 1 / 32, k = 10 | Plumbing check on any machine; numbers not reportable | ≤ 2 GiB host |
| `standard` | up to 1M; one-factor-at-a-time sweeps over n, d, batch, k, metric | Phase 0/1 single-GPU baseline study | ≤ 48 GiB host, ≤ 400 experiments |
| `large` | 10M × {128, 384, 768, 1536} | Scale behaviour | `--allow-large`, ≤ 200 GiB host |

Resource checks run before any data is generated: estimated host memory is compared with
the profile limit and with 80% of `MemAvailable`. GPU workspace is bounded by the index's
`max_workspace_bytes`, and the index refuses rather than oversubscribing. Use
`--dry-run` to see the plan and the skip decisions.

## Controlling variance

- Use exclusive GPU allocations where PACE allows. Record `CUDA_VISIBLE_DEVICES`, the node
  name, and nvidia-smi clocks and temperature (`monitor_gpu.sh`).
- Repeat runs on different days or nodes for headline numbers. Report the median over runs,
  and the spread.
- Pin the CPU thread count for CPU baselines (`OMP_NUM_THREADS`, `--cpus-per-task`) and
  record it.
- Don't compare numbers across GPU models, driver versions or CUDA versions without saying so.

## Reporting

`python -m benchmarks.reporting.generate_report --results <dir> --out <file>` builds a
self-contained HTML report (tables plus inline SVG scaling charts) from validated records.
Records that fail schema validation are excluded and listed. Without measured records, the
report states that experimental results are unavailable.
