"""Paired bootstrap for the difference between two models scored on the same rows."""
from __future__ import annotations

import numpy as np

DRAWS, SEED = 1000, 13


def set_draws(a: list[float], b: list[float], qids: list[str], rng: np.random.Generator, draws: int = DRAWS) -> tuple[float, np.ndarray]:
    """(mean of a - b, that mean in each bootstrap draw). Queries are resampled; rows sharing a query id stay together."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    unique, inverse = np.unique(np.asarray(qids), return_inverse=True)
    total, count = np.bincount(inverse, weights=d), np.bincount(inverse)
    pick = rng.integers(0, len(unique), (draws, len(unique)))
    return float(d.mean()), total[pick].sum(1) / count[pick].sum(1)


def paired(per_set: dict[str, tuple[list[float], list[float], list[str]]], groups: dict[str, list[str]],
           draws: int = DRAWS, seed: int = SEED) -> dict[str, dict]:
    """per_set: {set: (metric of model A per row, of model B per row, query ids)}; groups: {label: [set, ...]}.
    -> {set or label: {"diff", "low", "high", "significant"}}: A - B with its 95% interval. A group's value is the macro
    average over its sets, each set resampled on its own in every draw."""
    rng = np.random.default_rng(seed)
    means, boots, out = {}, {}, {}

    def entry(diff: float, boot: np.ndarray) -> dict:
        low, high = np.percentile(boot, [2.5, 97.5])
        return {"diff": diff, "low": float(low), "high": float(high), "significant": bool(low > 0 or high < 0)}

    for name, (a, b, qids) in per_set.items():
        means[name], boots[name] = set_draws(a, b, qids, rng, draws)
        out[name] = entry(means[name], boots[name])
    for label, names in groups.items():
        names = [n for n in names if n in means]
        if names:
            out[label] = {**entry(float(np.mean([means[n] for n in names])), np.mean([boots[n] for n in names], axis=0)), "sets": len(names)}
    return out
