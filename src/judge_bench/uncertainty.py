"""Bootstrap interval of a mean, resampled by source page."""

import numpy as np

from .core import SEED


def cluster_mean_interval(values, groups, resamples=10000):
    if not values:
        return {"estimate": None, "ci95": None, "sources": 0}
    unique = sorted(set(groups))
    totals = np.array(
        [sum(v for v, group in zip(values, groups, strict=True) if group == g) for g in unique]
    )
    counts = np.array([sum(group == g for group in groups) for g in unique])
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(resamples):
        index = rng.integers(0, len(unique), len(unique))
        samples.append(float(totals[index].sum() / counts[index].sum()))
    return {
        "estimate": float(np.mean(values)),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "sources": len(unique),
        "resamples": resamples,
    }
