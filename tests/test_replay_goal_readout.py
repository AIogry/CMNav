from cmnav.methods.replay_goal_readout import make_goal_examples, is_readout_probe_pair


def test_relabel_never_crosses_reset_or_trains_on_either_withheld_label():
    edges = [(i,i+1) for i in range(29)]
    transitions = [[s,i,t] for i,(s,t) in enumerate(edges)]
    rows = [{"transitions":transitions[:12]}, {"transitions":transitions[18:]}]
    train, probes = make_goal_examples(rows, edges, 8, 17)
    assert any(x[4] > 1 for x in train)
    assert all(not (s < 12 and g > 12) for s,_,_,g,_ in train+probes)
    assert all(not is_readout_probe_pair(s, g, 17) and not is_readout_probe_pair(s, t, 17) for s,_,t,g,_ in train)
    assert all(is_readout_probe_pair(s,g,17) for s,_,_,g,_ in probes)


def test_readout_uses_the_future_state_and_keeps_other_matrices_fixed():
    import torch
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.methods.replay_goal_readout import fit_replay_goal_readout

    def make_model():
        model = GenerativeCognitiveMapLearner(5, [(0,1),(0,2),(1,3),(2,4)], dimension=5, seed=3)
        model.Q = torch.eye(5)
        model.W.zero_()
        return model

    one, future = make_model(), make_model()
    frozen = {k:getattr(future,k).clone() for k in ("Q","V","G")}
    rows = [[0,0,1,3,2], [0,1,2,4,2]]
    for model, mode in [(one,"one_step"),(future,"future_goal")]:
        fit_replay_goal_readout(model,rows,mode=mode,steps=25,batch_size=16,learning_rate=.03,seed=91)
    assert one.W[:,3:].count_nonzero() == 0
    assert future.action_scores(0,3)[:2].argmax().item() == 0
    assert future.action_scores(0,4)[:2].argmax().item() == 1
    assert all(torch.equal(frozen[k],getattr(future,k)) for k in frozen)
