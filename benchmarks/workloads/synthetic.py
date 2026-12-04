# SPDX-License-Identifier: MIT
"""Deterministic synthetic embedding and query generators.

Every generator takes an explicit ``seed`` and uses ``numpy.random.default_rng``
(PCG64), so the same arguments produce bit-identical arrays across runs and
machines with the same NumPy major version. Outputs are float32, C-contiguous.

Database distributions
    uniform    U[-1, 1)^d
    gaussian   N(0, I_d)
    clustered  mixture of ``n_clusters`` isotropic Gaussians around N(0, I) centres

Query distributions (relative to a database ``base``)
    random        independent of the database (same distribution family)
    near          q = s * x_r + (1 - s) * noise, x_r a uniformly sampled row;
                  ``similarity`` s in [0, 1] controls query-to-dataset similarity
    zipfian       like ``near`` but rows are sampled with Zipf(alpha) popularity,
                  modelling skewed (cacheable) access
    time_varying  clustered queries whose cluster popularity drifts over
                  ``phases`` consecutive segments (workload shift)

These are for correctness tests and controlled experiments only. Real-data
benchmarks use the datasets described in datasets/README.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

__all__ = [
    "Workload",
    "uniform",
    "gaussian",
    "clustered",
    "random_queries",
    "near_queries",
    "zipfian_queries",
    "time_varying_queries",
    "make_workload",
    "estimate_bytes",
]


def _f32(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


def uniform(n: int, d: int, seed: int) -> np.ndarray:
    return _f32(np.random.default_rng(seed).uniform(-1.0, 1.0, size=(n, d)))


def gaussian(n: int, d: int, seed: int) -> np.ndarray:
    return _f32(np.random.default_rng(seed).standard_normal(size=(n, d)))


def _centres(n_clusters: int, d: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed ^ 0xC3A5).standard_normal(size=(n_clusters, d))


def clustered(n: int, d: int, seed: int, n_clusters: int = 64, spread: float = 0.1) -> np.ndarray:
    """Gaussian mixture; ``spread`` is the per-cluster std relative to unit-variance centres."""
    rng = np.random.default_rng(seed)
    centres = _centres(n_clusters, d, seed)
    labels = rng.integers(0, n_clusters, size=n)
    return _f32(centres[labels] + spread * rng.standard_normal(size=(n, d)))


def random_queries(nq: int, d: int, seed: int, distribution: str = "uniform") -> np.ndarray:
    return uniform(nq, d, seed) if distribution == "uniform" else gaussian(nq, d, seed)


def near_queries(base: np.ndarray, nq: int, seed: int, similarity: float = 0.9) -> np.ndarray:
    """Queries perturbed from random database rows.

    ``similarity`` = 1 reproduces database rows exactly (maximal ties / trivial
    search); 0 gives pure noise with the database's per-dimension scale.
    """
    if not 0.0 <= similarity <= 1.0:
        raise ValueError("similarity must be in [0, 1]")
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, base.shape[0], size=nq)
    noise = rng.standard_normal(size=(nq, base.shape[1])) * base.std(axis=0, keepdims=True)
    return _f32(similarity * base[rows] + (1.0 - similarity) * noise)


def zipf_probabilities(n: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = ranks ** (-alpha)
    return w / w.sum()


def zipfian_queries(
    base: np.ndarray, nq: int, seed: int, alpha: float = 1.1, similarity: float = 0.9
) -> np.ndarray:
    """Queries near database rows drawn with Zipf(alpha) popularity over a
    seeded random permutation of rows (so hot rows are not simply the first)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(base.shape[0])
    rows = perm[rng.choice(base.shape[0], size=nq, p=zipf_probabilities(base.shape[0], alpha))]
    noise = rng.standard_normal(size=(nq, base.shape[1])) * base.std(axis=0, keepdims=True)
    return _f32(similarity * base[rows] + (1.0 - similarity) * noise)


def time_varying_queries(
    nq: int,
    d: int,
    seed: int,
    n_clusters: int = 64,
    phases: int = 4,
    concentration: float = 0.5,
    spread: float = 0.1,
) -> np.ndarray:
    """Clustered queries whose cluster-popularity distribution changes per phase.

    Each of ``phases`` equal segments draws a fresh Dirichlet(concentration)
    popularity vector over the same cluster centres used by ``clustered`` with
    the same ``seed``. Row order is temporal order.
    """
    rng = np.random.default_rng(seed + 1)
    centres = _centres(n_clusters, d, seed)
    out = np.empty((nq, d), dtype=np.float64)
    bounds = np.linspace(0, nq, phases + 1).astype(int)
    for p in range(phases):
        lo, hi = bounds[p], bounds[p + 1]
        weights = rng.dirichlet(np.full(n_clusters, concentration))
        labels = rng.choice(n_clusters, size=hi - lo, p=weights)
        out[lo:hi] = centres[labels] + spread * rng.standard_normal(size=(hi - lo, d))
    return _f32(out)


@dataclass
class Workload:
    base: np.ndarray
    queries: np.ndarray
    metadata: Dict[str, object] = field(default_factory=dict)


def make_workload(
    n: int,
    d: int,
    nq: int,
    seed: int,
    base_distribution: str = "uniform",
    query_distribution: str = "near",
    similarity: float = 0.9,
    zipf_alpha: float = 1.1,
    n_clusters: int = 64,
    phases: int = 4,
) -> Workload:
    """Build a (base, queries) pair from named distributions."""
    if base_distribution == "uniform":
        base = uniform(n, d, seed)
    elif base_distribution == "gaussian":
        base = gaussian(n, d, seed)
    elif base_distribution == "clustered":
        base = clustered(n, d, seed, n_clusters=n_clusters)
    else:
        raise ValueError(f"unknown base distribution {base_distribution!r}")

    qseed = seed + 7919
    if query_distribution == "random":
        q = random_queries(nq, d, qseed, "gaussian" if base_distribution != "uniform" else "uniform")
    elif query_distribution == "near":
        q = near_queries(base, nq, qseed, similarity)
    elif query_distribution == "zipfian":
        q = zipfian_queries(base, nq, qseed, zipf_alpha, similarity)
    elif query_distribution == "time_varying":
        q = time_varying_queries(nq, d, seed, n_clusters=n_clusters, phases=phases)
    else:
        raise ValueError(f"unknown query distribution {query_distribution!r}")

    meta = dict(
        n=n, d=d, nq=nq, seed=seed, base_distribution=base_distribution,
        query_distribution=query_distribution, similarity=similarity,
        zipf_alpha=zipf_alpha, n_clusters=n_clusters, phases=phases,
    )
    return Workload(base=base, queries=q, metadata=meta)


def estimate_bytes(n: int, d: int, nq: int, k: Optional[int] = None) -> int:
    """Rough host memory needed to generate a workload and its ground truth."""
    k = k or 100
    return 4 * (n * d + nq * d) * 3 + 12 * nq * k + 8 * n * d  # float64 temporaries in generators
