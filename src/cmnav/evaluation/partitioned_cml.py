"""Execute independent regional CMLs through a directed portal interface.

Low CMLs receive actual node feedback and current legal internal actions.
High CML receives completed-macro feedback. High GCML imagines a whole macro
route using learned G/V, then executes it. The symbolic reference reads the
same explicit portal graph. Stored fine-path witnesses are never executed.
"""
from __future__ import annotations

from collections import Counter
from time import perf_counter
import torch
import numpy as np

from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.planning.graph_routes import breadth_first_routes, dijkstra_route
from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse


HIGH_METHODS = ("dijkstra", "cml", "gcml_zero", "gcml_sample", "flow")


def fixed_macro_flow(model, edges, start, goal, *, tolerance=1e-7, iterations=4000):
    encoding = model.Q.detach().cpu().numpy().astype(np.float64)
    forward = np.stack([encoding[:, target] - encoding[:, source] for source, target in edges], axis=1)
    solver = NonnegativeDisplacementInverse(forward)
    result = solver.solve(encoding[:, goal] - encoding[:, start], tolerance=tolerance, max_iterations=iterations)
    flow = result.pop("flow")
    result.pop("dual_state")
    current, visited, planned = start, {start}, []
    if result["converged"]:
        for _ in range(model.n_states):
            if current == goal:
                break
            legal = [action for action, (source, _) in enumerate(edges) if source == current and flow[action] > 1e-6]
            if not legal:
                break
            action = max(legal, key=lambda index: (flow[index], -index))
            planned.append(action)
            current = edges[action][1]
            if current in visited:
                break
            visited.add(current)
    return {"actions": planned if current == goal else None, "flow": flow.tolist(), "solver": result,
            "setup_seconds": solver.setup_seconds,
            "information": "calibrate_macro_forward_from_observed_interface_and_high_Q;global_nonnegative_flow;no_learned_future_gate"}


def choose_portal_attachments(interface, start, goal, mode="nearest"):
    """Select concrete handoff states, optionally checking binary macro reachability.

    reachable_nearest adds explicit symbolic reachability preprocessing. It
    exposes no high route or goal-distance scores to either neural planner.
    """
    owner, distance, ports = interface["owner"], interface["local_distances"], interface["port_nodes"]
    starts = [p for p in ports if owner[p] == owner[start] and distance[start][p] >= 0]
    goals = [p for p in ports if owner[p] == owner[goal] and distance[p][goal] >= 0]
    if mode not in {"nearest", "reachable_nearest"}:
        raise ValueError("Unknown directed attachment policy")
    if not starts or not goals:
        return None
    if mode == "nearest":
        return {"entry": min(starts, key=lambda p:(distance[start][p],p)),
                "exit": min(goals, key=lambda p:(distance[p][goal],p)),
                "selection": "within_region_observed_distance_then_id", "reachability_search_expansions": 0}
    ids = {p:i for i,p in enumerate(ports)}
    candidates, expansions = [], 0
    for a in starts:
        reachable = breadth_first_routes(len(ports), interface["edges"], ids[a])
        expansions += len(reachable)
        for b in goals:
            if ids[b] in reachable:
                candidates.append((distance[start][a]+distance[b][goal],distance[start][a],a,b))
    if not candidates:
        return None
    _, _, entry, exit_port = min(candidates)
    return {"entry": entry, "exit": exit_port,
            "selection": "binary_macro_reachability_then_local_attachment_costs",
            "reachability_search_expansions": expansions}


class _Execution:
    def __init__(self, graph, interface, global_model, regional_models, high_model, start, goal, config, seed):
        self.graph, self.interface = graph, interface
        self.global_model, self.regional_models, self.high_model = global_model, regional_models, high_model
        self.start, self.goal, self.current, self.config = start, goal, start, config
        self.nodes, self.actions, self.queries, self.high_decisions = [start], [], [], []
        self.counts = Counter(model_decisions=0, low_score_queries=0, high_score_queries=0,
                              dense_readout_macs=0, imagined_transitions=0, graph_expansions=0,
                              bridge_steps=0, local_steps=0)
        self.outgoing = graph.outgoing()
        self.maps = [{node: i for i, node in enumerate(r["nodes"])} for r in interface["regions"]]
        self.action_maps = [{a: i for i, a in enumerate(r["global_actions"])} for r in interface["regions"]]
        self.port_ids = {node: i for i, node in enumerate(interface["port_nodes"])}
        for i, model in enumerate([global_model, high_model, *regional_models]):
            if model is not None:
                model.reset_planning_rng(seed + i * 1009)

    def _room(self, node):
        return self.interface["owner"][node]

    def move(self, action, *, bridge=False):
        if len(self.actions) >= self.config["max_graph_steps"]:
            return "execution_budget_exhausted"
        if not 0 <= action < len(self.graph.edges) or self.graph.edges[action][0] != self.current:
            return "invalid_fine_action"
        self.current = self.graph.edges[action][1]
        self.actions.append(action)
        self.nodes.append(self.current)
        self.counts["bridge_steps" if bridge else "local_steps"] += 1
        return "goal_reached" if self.current == self.goal else "moved"

    def score(self, model, state, target, level):
        self.counts[level + "_score_queries"] += 1
        self.counts["dense_readout_macs"] += model.dimension * model.n_edges
        return model.action_scores(state, target)

    def local(self, target, controller, region=None):
        query = {"start": self.current, "goal": target, "region": region, "controller": controller,
                 "reference": self.config["reference"], "actions": [], "decision_log": [],
                 "model_decisions_before": self.counts["model_decisions"]}
        self.queries.append(query)
        if self.current == target:
            query["status"] = "arrived"
            return "arrived"
        if region is not None and (self._room(self.current) != region or self._room(target) != region):
            raise ValueError("Local call is outside its declared region")
        model = self.regional_models[region] if controller == "regional" else self.global_model
        if model is None:
            query["status"] = "empty_local_model"
            return query["status"]
        state_id = self.maps[region].get if controller == "regional" else lambda x: x
        action_id = self.action_maps[region].get if controller == "regional" else lambda x: x
        anchor, destination = state_id(self.current), state_id(target)
        held = None
        visited = {self.current}
        horizon = (2*len(self.interface["regions"][region]["nodes"]) if region is not None else 2*self.graph.n_states)
        status = "local_horizon_exhausted"
        for _ in range(horizon):
            if self.counts["model_decisions"] >= self.config["max_model_decisions"]:
                status = "model_budget_exhausted"; break
            legal = [a for a in self.outgoing[self.current]
                     if region is None or self._room(self.graph.edges[a][1]) == region]
            if not legal:
                status = "empty_current_affordance"; break
            if held is None:
                scores = self.score(model, anchor if self.config["reference"] == "initial" else state_id(self.current), destination, "low")
                if self.config["reference"] == "initial":
                    held = scores
            else:
                scores = held
            local_actions = [action_id(a) for a in legal]
            values = scores[local_actions]
            action = legal[int(values.argmax().item())]
            self.counts["model_decisions"] += 1
            query["decision_log"].append({"state": self.current, "action": action, "eligible_actions": legal,
                                           "scores": values.detach().cpu().tolist()})
            moved = self.move(action)
            if moved not in {"moved", "goal_reached"}:
                status = moved; break
            query["actions"].append(action)
            if self.current in {target, self.goal}:
                status = "arrived"; break
            if self.current in visited:
                status = "local_state_cycle"; break
            visited.add(self.current)
        query.update(status=status, end=self.current, model_decisions_after=self.counts["model_decisions"])
        return status

    def imagine(self, model, state, goal, edges, costs, method, level):
        candidates = 1 if method == "gcml_zero" else self.config["gcml_candidates"]
        horizon = 2 * model.n_states
        remaining = self.config["max_model_decisions"] - self.counts["model_decisions"]
        candidates = min(candidates, remaining // horizon)
        if candidates < 1:
            return None, {"status": "model_budget_exhausted"}
        outgoing = [i for i, (source, _) in enumerate(edges) if source == state]
        _, plan = model.plan_with_diagnostics(state, goal, outgoing, costs, candidates=candidates,
            horizon=horizon, noise_scale=0. if method == "gcml_zero" else self.config["noise_scale"],
            affordance_mode="learned", first_step_affordance_mode="observed_graph",
            association_radius=self.config["association_radius"], utility_reference=self.config["reference"],
            noise_schedule="indexed_full")
        self.counts["model_decisions"] += plan["model_transitions"]
        self.counts["imagined_transitions"] += plan["model_transitions"]
        gate_vectors = (sum(len(c["actions"]) + int(c["termination"] == "empty_affordance")
                            for c in plan["candidates"]) if plan["candidate_edges"] and state != goal else 0)
        score_vectors = (candidates if self.config["reference"] == "initial" and gate_vectors else gate_vectors)
        self.counts["gcml_gate_vectors"] += gate_vectors
        self.counts["gcml_score_vectors"] += score_vectors
        # Dense W/G multiply-accumulates only; retrieval and bookkeeping extra.
        self.counts["dense_readout_macs"] += model.dimension * model.n_edges * (gate_vectors + score_vectors)
        candidate = next((c for c in plan["candidates"] if c["id"] == plan["selected_candidate_id"]), None)
        actions = candidate["actions"] if candidate is not None else None
        audits = [audit_graph_actions(c["actions"], state, goal, edges, costs) for c in plan["candidates"]]
        return actions, {"level": level, "status": plan["branch"], "planning": plan,
                         "candidate_audits_not_used_for_selection": audits}

    def macro(self, action, controller):
        record = self.interface["macros"][action]
        if record["source_node"] != self.current:
            return "invalid_high_action"
        if record["kind"] == "bridge":
            status = self.move(record["bridge_action"], bridge=True)
            return "arrived" if status in {"moved", "goal_reached"} else status
        return self.local(record["target_node"], controller, record["region"])


def evaluate_partitioned_task(graph, interface, global_model, regional_models, high_model,
                              *, start, goal, controller, high_method, config, seed):
    if controller not in {"global", "regional"} or high_method not in {*HIGH_METHODS, "flat_cml", "flat_gcml_zero", "flat_gcml_sample"}:
        raise ValueError("Unknown regional controller/high planner")
    if config["reference"] not in {"current", "initial"}:
        raise ValueError("Unknown CML score reference")
    if global_model.n_states != graph.n_states or global_model.edges != graph.edges:
        raise ValueError("Global model vocabulary differs from the observed graph")
    if controller == "regional" and len(regional_models) != len(interface["regions"]):
        raise ValueError("Regional model bank does not cover every region")
    for region, model in enumerate(regional_models):
        record = interface["regions"][region]
        if model is None:
            if controller == "regional" and record["edges"]:
                raise ValueError("A nontrivial region has no local model")
        elif model.n_states != len(record["nodes"]) or model.edges != tuple(map(tuple, record["edges"])):
            raise ValueError("Local model vocabulary differs from its region interface")
    if high_model is not None and (high_model.n_states != len(interface["port_nodes"])
                                  or high_model.edges != tuple(map(tuple, interface["edges"]))):
        raise ValueError("High model vocabulary differs from portal identities")
    if high_method in {"cml", "gcml_zero", "gcml_sample", "flow"} and interface["edges"] and high_model is None:
        raise ValueError("Neural high-level planning needs a matching high model")
    started = perf_counter()
    task = _Execution(graph, interface, global_model, regional_models, high_model, start, goal, config, seed)
    attachments, high_plan = None, None
    stage, status = "initial", "arrived"
    if start != goal and high_method == "flat_cml":
        stage, status = "flat", task.local(goal, "global")
    elif start != goal and high_method.startswith("flat_gcml"):
        stage = "flat_imagination"
        actions, high_plan = task.imagine(global_model, start, goal, graph.edges, [1.]*len(graph.edges),
                                         high_method.replace("flat_", ""), "low")
        if actions is None:
            status = high_plan["status"]
        else:
            status, stage = "arrived", "flat_execution"
            for action in actions:
                moved = task.move(action)
                if moved == "goal_reached":
                    break
                if moved != "moved":
                    status = moved; break
            if task.current != goal and status == "arrived":
                status = "false_predicted_arrival"
    elif start != goal:
        owner, distance, ports = interface["owner"], interface["local_distances"], interface["port_nodes"]
        if owner[start] == owner[goal] and distance[start][goal] >= 0:
            stage, status = "same_region", task.local(goal, controller, owner[start])
        else:
            attachments = choose_portal_attachments(interface, start, goal, config.get("attachment_mode", "nearest"))
            if attachments is None:
                stage, status = "attachment", "no_directed_attachment"
            else:
                entry, exit_port = attachments["entry"], attachments["exit"]
                task.counts["attachment_search_expansions"] += attachments["reachability_search_expansions"]
                stage, status = "entry", task.local(entry, controller, owner[start])
                if status == "arrived" and task.current != goal:
                    high_start, high_goal = task.port_ids[entry], task.port_ids[exit_port]
                    costs = [r["cost"] for r in interface["macros"]]
                    if high_method == "dijkstra":
                        high_plan = dijkstra_route(len(ports), interface["edges"], costs, high_start, high_goal)
                        task.counts["graph_expansions"] += high_plan["expansions"]
                        planned = high_plan["actions"]
                    elif high_method == "flow":
                        high_plan = fixed_macro_flow(high_model, interface["edges"], high_start, high_goal)
                        task.counts["flow_solves"] += 1
                        task.counts["flow_matrix_vector_products"] += high_plan["solver"].get("dual_matrix_vector_products", 0)
                        planned = high_plan["actions"]
                    elif high_method.startswith("gcml"):
                        planned, high_plan = task.imagine(high_model, high_start, high_goal,
                            interface["edges"], costs, high_method, "high")
                    else:
                        planned = []  # CML chooses only after actual macro completion.
                    stage = "high_planning"
                    if planned is None:
                        status = "no_high_plan"
                    elif high_method == "cml":
                        visited, held = {high_start}, None
                        status = "high_horizon_exhausted"
                        for _ in range(2*max(1, len(ports))):
                            source = task.port_ids[task.current]
                            if source == high_goal or task.current == goal:
                                status = "arrived"; break
                            if task.counts["model_decisions"] >= config["max_model_decisions"]:
                                status = "model_budget_exhausted"; break
                            legal = [a for a, (s, _) in enumerate(interface["edges"]) if s == source]
                            if not legal:
                                status = "empty_high_affordance"; break
                            if held is None:
                                scores = task.score(high_model, high_start if config["reference"] == "initial" else source, high_goal, "high")
                                if config["reference"] == "initial":
                                    held = scores
                            else:
                                scores = held
                            values = scores[legal]
                            action = legal[int(values.argmax().item())]
                            task.counts["model_decisions"] += 1
                            task.high_decisions.append({"source": source, "action": action, "eligible_actions": legal,
                                                        "scores": values.detach().cpu().tolist()})
                            stage, status = "macro_execution", task.macro(action, controller)
                            if status != "arrived" or task.current == goal:
                                break
                            successor = task.port_ids[task.current]
                            if successor == high_goal:
                                break
                            if successor in visited:
                                status = "high_state_cycle"; break
                            visited.add(successor)
                    else:
                        status = "arrived"
                        for action in planned:
                            stage, status = "macro_execution", task.macro(action, controller)
                            if status != "arrived" or task.current == goal:
                                break
                    if status == "arrived" and task.current != goal:
                        if task.current != exit_port:
                            status = "false_predicted_high_arrival"
                        else:
                            stage, status = "exit", task.local(goal, controller, owner[goal])
    success = task.current == goal
    audit = audit_graph_actions(task.actions, start, goal, graph.edges, [1.]*len(graph.edges))
    if not audit["continuous_valid"] or audit["graph_arrived"] != success:
        raise RuntimeError("Regional execution audit disagrees with its claimed route")
    return {"start": start, "goal": goal, "controller": controller, "high_method": high_method,
            "success": success, "status": "goal_reached" if success else status,
            "failure_stage": None if success else stage, "nodes": task.nodes, "actions": task.actions,
            "graph_steps": len(task.actions), "counts": dict(task.counts), "queries": task.queries,
            "attachments": attachments, "high_plan": high_plan, "high_decisions": task.high_decisions,
            "elapsed_seconds": perf_counter()-started, "config": config, "audit": audit,
            "information": {"low": "actual_state_feedback_and_observed_current_internal_actions",
                "high_cml": "actual_completed_macro_feedback_and_observed_current_macro_availability",
                "high_gcml": "continuous_imagination;learned_future_G_and_V;no_audit_repair",
                "high_flow": "query_fixed_nonnegative_macro_flow_on_calibrated_observed_interface;extra_global_solve",
                "bridge": "one_explicit_previously_observed_boundary_action;reset_to_destination_local_code",
                "witness_execution": False, "failures": "terminate_without_fallback_or_retraining"}}
