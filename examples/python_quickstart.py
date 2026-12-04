# SPDX-License-Identifier: MIT
"""Python quickstart. Requires the compiled extension (`pip install .`).

    python examples/python_quickstart.py            # CPU
    python examples/python_quickstart.py cuda:0     # CUDA build + GPU
"""

import sys

import numpy as np

import warpindex

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
rng = np.random.default_rng(0)
vectors = rng.random((10000, 128), dtype=np.float32)
queries = rng.random((32, 128), dtype=np.float32)

index = warpindex.FlatIndex(dimension=128, metric="l2", device=device)
index.add(vectors)
distances, ids = index.search(queries, k=10)

# Cross-check against the independent NumPy reference.
_, ids_ref = warpindex.reference.exact_search(vectors, queries, 10, "l2")
agreement = float((ids == ids_ref).mean())
print(index)
print("first query neighbours:", ids[0].tolist())
print(f"ID agreement with NumPy reference: {agreement:.4f}")
