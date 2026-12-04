# Datasets

Nothing in this directory except this README is tracked by git (see `.gitignore`).
**No dataset has been downloaded yet.** Phase 0 uses only the deterministic synthetic
generators in `benchmarks/workloads/synthetic.py`.

## Real-data benchmarks to use later

Check every licence and download source before use. Store data on cluster scratch
storage, not in the repository.

| Dataset | Size / dim | Type | Metric | Source (verify before use) |
|---|---|---|---|---|
| SIFT1M | 1M × 128, 10k queries | uint8-range float | L2 | INRIA TEXMEX corpus (`ANN_SIFT1M`), `.fvecs`/`.ivecs` |
| GIST1M | 1M × 960, 1k queries | float | L2 | INRIA TEXMEX corpus (`ANN_GIST1M`) |
| Deep1B | 1B × 96 (10M/100M subsets common) | float | L2 / IP | Yandex Deep1B; big-ann-benchmarks distribution |
| BIGANN (SIFT1B) | 1B × 128 | uint8 | L2 | TEXMEX / big-ann-benchmarks `bigann` |
| BEIR embeddings | corpus-dependent × 384–1024 | float | cosine / IP | Generate from BEIR corpora with a fixed, recorded encoder (no official embedding release) |
| MS MARCO embeddings | 8.8M passages × 384–1024 | float | cosine / IP | Generate from MS MARCO passages with a recorded encoder and version |

Plan for loaders (Phase 2/9): readers for `.fvecs/.bvecs/.ivecs` and big-ann `.fbin/.u8bin/.ibin`
that memory-map files, checksum them (SHA-256 recorded in result metadata) and slice
subsets deterministically. For generated embedding sets (BEIR, MS MARCO), record the
encoder name and version, the pooling, normalisation, precision and corpus version, so
the vectors can be reproduced exactly.

Suggested layout (ignored by git): `datasets/<name>/{base,query,groundtruth}.<ext>` plus `datasets/<name>/MANIFEST.json`.
