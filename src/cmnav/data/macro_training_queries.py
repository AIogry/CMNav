"""Freeze distance-matched evaluation queries on an already observed directed graph."""
from __future__ import annotations

from hashlib import sha256
from numbers import Integral
from typing import Iterable, Sequence

import numpy as np

from cmnav.data.graph_queries import stratified_queries
from cmnav.runtime.artifacts import canonical_json_bytes


def _validated_pairs(rows, distances, name):
    pairs = []
    for row in rows:
        if len(row) != 2 or any(isinstance(x, bool) or not isinstance(x, Integral) for x in row):
            raise ValueError(f"{name} requires ordered integer endpoint pairs")
        start, goal = map(int, row)
        if (min(start, goal) < 0 or max(start, goal) >= len(distances)
                or distances[start, goal] < 1):
            raise ValueError(f"{name} contains invalid or unreachable endpoints {row}")
        pairs.append((start, goal))
    return pairs


def build_macro_training_cohorts(
    distances: np.ndarray,
    development_pairs: Iterable[Sequence[int]],
    attachment_probe_pairs: Iterable[Sequence[int]],
    *,
    bins: list[list[int]],
    per_bin: int,
    seed: int,
    macro_probe_pairs: Iterable[Sequence[int]] = (),
) -> dict:
    """Keep paired historical queries and sample disjoint queries without replacement.

    Distances are integer shortest directed path lengths with -1 for unreachable
    pairs. Repeated previous probe records are expected across model conditions.
    The evaluation queue must be fixed before observing new model outcomes.
    """
    distances = np.asarray(distances)
    if (distances.ndim != 2 or distances.shape[0] != distances.shape[1]
            or not np.issubdtype(distances.dtype, np.signedinteger)
            or (np.diag(distances) != 0).any() or not bins):
        raise ValueError("Expected directed signed-integer hop distances and nonempty bins")
    development = _validated_pairs(development_pairs, distances, "development cohort")
    if not development or len(set(development)) != len(development):
        raise ValueError("Development cohort must be nonempty and unique")
    attachments = _validated_pairs(attachment_probe_pairs, distances, "attachment probes")
    macros = _validated_pairs(macro_probe_pairs, distances, "macro probes")
    excluded = set(development) | set(attachments) | set(macros)
    eligible = distances.copy()
    for start, goal in excluded:
        eligible[start, goal] = -1
    new_queries, selection = stratified_queries(eligible, bins, per_bin, seed)
    for row in selection['bins']:
        if row['selected'] != per_bin:
            raise ValueError(f"Insufficient eligible pairs for distance bin {row['lower']}..{row['upper']}")
        low, high = row['lower'], row['upper']
        row['before_exclusions'] = int(np.count_nonzero((distances >= low) & (distances <= high)))
        row['development_in_bin'] = sum(low <= int(distances[s, g]) <= high for s, g in development)
    fresh = set(new_queries)
    if len(fresh) != len(new_queries) or fresh & excluded:
        raise RuntimeError("New query cohort contains repeated or excluded pairs")
    return {
        'development': [list(pair) for pair in development],
        'new_queries': [list(pair) for pair in new_queries],
        'metadata': {
            'schema': 'cmnav.macro_training_queries.v1',
            'scope': 'new_ordered_goal_queries_on_same_known_scene_and_transition_graph',
            'selection': selection,
            'development_pair_count': len(development),
            'development_pairs_sha256': sha256(canonical_json_bytes(development)).hexdigest(),
            'new_pairs_sha256': sha256(canonical_json_bytes(new_queries)).hexdigest(),
            'excluded_pairs_sha256': sha256(canonical_json_bytes(sorted(excluded))).hexdigest(),
            'excluded_unique_count': len(excluded),
            'attachment_probe_record_count': len(attachments),
            'attachment_probe_unique_count': len(set(attachments)),
            'macro_probe_record_count': len(macros),
            'macro_probe_unique_count': len(set(macros)),
            'new_query_duplicates': len(new_queries) - len(fresh),
            'new_query_overlap_with_exclusions': len(excluded & fresh),
            'graph_reachable_distinct_pairs_before_exclusions': int(np.count_nonzero(distances > 0)),
        },
    }
