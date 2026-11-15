"""Deterministic, pre-outcome graph-query cohorts with explicit distance bins."""
from __future__ import annotations

from typing import Any
import numpy as np


def stratified_queries(distances: np.ndarray, bins: list[list[int]], per_bin: int,
                       seed: int) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1] or per_bin < 1:
        raise ValueError("Invalid distance matrix or per-bin sample size")
    rng = np.random.default_rng(seed)
    tasks, records = [], []
    previous = 0
    for lower, upper in bins:
        if not 0 < lower <= upper or lower <= previous:
            raise ValueError("Distance bins must be positive, ordered, and disjoint")
        previous = upper
        candidates = np.argwhere((distances >= lower) & (distances <= upper))
        count = min(per_bin, len(candidates))
        indices = rng.choice(len(candidates), count, replace=False) if count else []
        tasks.extend((int(candidates[i, 0]), int(candidates[i, 1])) for i in indices)
        records.append({"lower": lower, "upper": upper, "eligible": len(candidates), "selected": count})
    return tasks, {"seed": seed, "per_bin": per_bin, "bins": records,
                   "distance_labels_used_only_for_cohort_selection_and_audit": True,
                   "selected_pairs": len(tasks), "reachable_distinct_pairs": int((distances > 0).sum())}
