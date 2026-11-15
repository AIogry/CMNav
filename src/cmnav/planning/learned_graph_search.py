"""Bounded systematic search in a learned CML transition model.

This is explicitly a graph-search augmentation, not a new completeness theorem
or a claim that one local CML query is complete. It has no observed edge-target
table or distance labels. G proposes actions, Q+V predicts successors, and
confident nearest-Q retrieval creates a discrete model. Search stores visited
states and can backtrack internally. Only a returned route is later executed.
"""
from __future__ import annotations

from typing import Any, Sequence
from collections import deque
import random

import torch


@torch.no_grad()
def search_learned_graph(model, start: int, goal: int, *, transition_budget: int,
                         initial_outgoing: Sequence[int] | None = None,
                         affordance_threshold: float = .5, association_radius: float = .1,
                         association_margin: float = .1, utility_reference: str = "current",
                         ordering: str = "cml", ordering_seed: int = 0,
                         strategy: str = "depth_first", max_depth: int | None = None,
                         goal_test: str = "pop") -> dict[str, Any]:
    if not 0 <= start < model.n_states or not 0 <= goal < model.n_states:
        raise ValueError("Search endpoints are outside the model vocabulary")
    if isinstance(transition_budget, bool) or not isinstance(transition_budget, int) or transition_budget < 1:
        raise ValueError("transition_budget must be a positive integer")
    if utility_reference not in {"current", "initial"} or not 0 <= affordance_threshold <= 1:
        raise ValueError("Invalid utility reference or affordance threshold")
    if ordering not in {"cml", "action_id", "random"}:
        raise ValueError("Unknown learned-search successor ordering")
    if strategy not in {"depth_first", "breadth_first"}:
        raise ValueError("Unknown learned-search strategy")
    if goal_test not in {"pop", "discovery"}:
        raise ValueError("Unknown goal test timing")
    if max_depth is not None and (strategy != "breadth_first" or type(max_depth) is not int or max_depth < 1):
        raise ValueError("A positive depth limit is supported only by breadth-first search")
    ordering_rng = random.Random(ordering_seed)
    if initial_outgoing is not None and any(not 0 <= action < model.n_edges for action in initial_outgoing):
        raise ValueError("Initial actions are outside the vocabulary")
    stack = deque([start])
    discovered = {start}
    depths = {start: 0}
    parents: dict[int, tuple[int, int]] = {}
    trace = []
    transitions = expansions = score_queries = 0
    budget_limited = False
    depth_limited = False
    fixed = None
    status = "model_exhausted"
    result_actions = None
    def path_to(node):
        actions = []
        while node != start:
            node, action = parents[node]
            actions.append(action)
        return list(reversed(actions))
    while stack:
        state = stack.pop() if strategy == "depth_first" else stack.popleft()
        if state == goal:
            result_actions = path_to(goal)
            status = "predicted_goal"
            break
        if max_depth is not None and depths[state] >= max_depth:
            depth_limited = True
            continue
        if transitions == transition_budget:
            budget_limited = True
            continue
        expansions += 1
        if ordering != "cml":
            scores = None
        elif fixed is None or utility_reference == "current":
            scores = model.action_scores(state, goal)
            score_queries += 1
            if utility_reference == "initial":
                fixed = scores
        else:
            scores = fixed
        if state == start and initial_outgoing is not None:
            candidates = sorted(set(initial_outgoing))
            mask_source = "observed_current_actions"
        else:
            raw = model.G @ model.Q[:, state]
            if not bool(torch.isfinite(raw).all().item()):
                raise FloatingPointError("Nonfinite learned availability")
            candidates = (raw >= affordance_threshold).nonzero(as_tuple=False).flatten().cpu().tolist()
            mask_source = "learned_G_at_retrieved_prototype"
        if ordering == "cml":
            candidates.sort(key=lambda action: (-float(scores[action].item()), action))
        elif ordering == "random":
            ordering_rng.shuffle(candidates)
        else:
            candidates.sort()
        remaining = transition_budget - transitions
        if len(candidates) > remaining:
            candidates = candidates[:remaining]
            budget_limited = True
        if not candidates:
            trace.append({"state": state, "mask_source": mask_source, "candidates": []})
            continue
        latent = model.Q[:, state, None] + model.V[:, candidates]
        associations = model.associate_states(latent, radius=association_radius, margin=association_margin)
        transitions += len(candidates)
        proposed = []
        children = []
        for action, association in zip(candidates, associations):
            target = association["node"]
            accepted = association["associated"] and target not in discovered
            proposed.append({"action": action, "score": float(scores[action].item()) if scores is not None else None,
                             "association": association, "new_state": accepted})
            if accepted:
                discovered.add(target)
                parents[target] = (state, action)
                depths[target] = depths[state] + 1
                children.append(target)
        # Highest-scoring child is the next one popped. All other children remain
        # available even if that branch later fails; no environmental reset occurs.
        stack.extend(reversed(children) if strategy == "depth_first" else children)
        trace.append({"state": state, "mask_source": mask_source, "candidates": proposed})
        if goal_test == "discovery" and goal in discovered:
            # The goal parent is fixed on first discovery. Stopping here keeps
            # that same path; the complete prediction batch has already been paid.
            result_actions = path_to(goal)
            status = "predicted_goal"
            break
    if result_actions is None and budget_limited:
        status = "model_budget_exhausted"
    elif result_actions is None and depth_limited:
        status = "horizon_exhausted"
    return {"start": start, "goal": goal, "status": status, "actions": result_actions,
            "predicted_arrived": result_actions is not None, "model_transitions": transitions,
            "transition_budget": transition_budget, "expanded_states": expansions,
            "discovered_states": len(discovered), "score_queries": score_queries, "trace": trace,
            "utility_reference": utility_reference,
            "strategy": strategy, "max_depth": max_depth,
            "goal_test": goal_test,
            "ordering": ordering, "ordering_seed": ordering_seed if ordering == "random" else None,
            "information": {"first_mask": "observed_current_actions" if initial_outgoing is not None else "learned_G",
                            "future_mask": "learned_G", "successor": "confident_nearest_Q_of_Qcurrent_plus_Vaction",
                            "projection": "retrieved_Q_prototype_for_each_expansion",
                            "observed_edge_targets_used": False, "goal_distances_used": False,
                            "search": strategy + "_with_explicit_sibling_order_and_visited_memory",
                            "path_objective": "minimum_predicted_hops" if strategy == "breadth_first" else "first_goal_found",
                            "completeness_condition": "correct_complete_discrete_learned_model_and_sufficient_transition_budget"}}
