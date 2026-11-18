import pytest

from cmnav.methods.macro_route_supervision import build_route_supervision
from cmnav.methods.replay_goal_readout import is_readout_probe_pair


def weighted_diamond():
    # Both two-step routes to 3 cost 3; the direct macro costs 5.
    edges = [(0,1),(0,2),(2,3),(1,3),(0,3)]
    costs = [1,2,1,2,5]
    return {'port_nodes': [10,11,12,13,14], 'edges': edges, 'macros': [
        {'action':a,'source':s,'target':t,'cost':costs[a]} for a,(s,t) in enumerate(edges)]}


def test_cost_sensitive_labels_preserve_optimal_replay_tie_and_exact_pair_multiplicity():
    interface = weighted_diamond()
    split = next(n for n in range(100) if not is_readout_probe_pair(0,3,n) and is_readout_probe_pair(2,3,n))
    result = build_route_supervision(interface, [[0,1,2,3,2],[0,4,3,3,1],[0,1,2,3,2]],
                                     split_seed=split,shuffle_seed=19)
    assert result['matched_rows'] == [[0,1,2,3,2],[0,0,1,3,2],[0,1,2,3,2]]
    assert result['metadata']['matched_labels_changed'] == 1
    training = {(s,g):a for s,a,_,g,_ in result['broad_rows']}
    assert training[0,3] == 0 and len(training)==len(result['broad_rows'])
    probes = {(s,g) for s,_,_,g,_ in result['probe_rows']}
    assert not probes.intersection(training) and (2,3) in probes
    assert all(is_readout_probe_pair(s,g,split) for s,g in probes)
    assert set(training)|probes == {(0,1),(0,2),(0,3),(1,3),(2,3)}
    with pytest.raises(ValueError,match='Invalid replay'):
        build_route_supervision(interface, [[2,2,3,3,1]],split_seed=split,shuffle_seed=19)


def test_invalid_cost_is_rejected():
    interface = weighted_diamond()
    interface['macros'][0]['cost'] = 0
    with pytest.raises(ValueError,match='positive costs'):
        build_route_supervision(interface, [], split_seed=0, shuffle_seed=1)
