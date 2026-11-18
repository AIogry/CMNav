import hashlib

import numpy as np
import pytest

from cmnav.data.macro_training_queries import build_macro_training_cohorts
from cmnav.runtime.artifacts import canonical_json_bytes


def _directed_path():
    ids = np.arange(15)
    hops = ids[None, :] - ids[:, None]
    return np.maximum(-1, hops)


def test_frozen_query_bins_exclude_repeated_probes_without_altering_distances():
    distances = _directed_path()
    development = [[1, 2], [1, 7], [3, 12]]
    attachments = [[0, 1], [0, 1], [4, 9]]
    macros = [[0, 2], [1, 7]]
    args = dict(bins=[[1, 4], [5, 8], [9, 14]], per_bin=4, seed=34601, macro_probe_pairs=macros)
    record = build_macro_training_cohorts(distances, development, attachments, **args)
    assert record == build_macro_training_cohorts(distances, development, attachments, **args)
    assert record['development'] == development
    new = record['new_queries']
    assert len(set(map(tuple, new))) == 12
    assert not set(map(tuple, new)) & set(map(tuple, development + attachments + macros))
    metadata = record['metadata']
    assert metadata['new_pairs_sha256'] == hashlib.sha256(canonical_json_bytes(new)).hexdigest()
    assert metadata['excluded_unique_count'] == 6
    for row in metadata['selection']['bins']:
        assert sum(row['lower'] <= distances[s, g] <= row['upper'] for s, g in new) == 4
    np.testing.assert_array_equal(distances, _directed_path())


def test_short_distance_bin_does_not_silently_degrade_to_an_empty_stratum():
    with pytest.raises(ValueError, match='Insufficient eligible'):
        build_macro_training_cohorts(_directed_path(), [(0, 14)], [], bins=[[14, 14]], per_bin=1, seed=3)


def test_invalid_historical_inputs_abort_instead_of_mutating_the_frozen_comparison():
    for development in ([[0, 1], [0, 1]], [[-1, 3]], [[2, 1]], [[1.5, 4]]):
        with pytest.raises(ValueError):
            build_macro_training_cohorts(_directed_path(), development, [], bins=[[1, 3]], per_bin=1, seed=4)
