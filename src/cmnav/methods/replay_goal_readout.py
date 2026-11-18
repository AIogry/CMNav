"""Fit the CML action readout using achieved goals within directed replay segments."""
from __future__ import annotations

import hashlib
from collections import Counter

import torch
from torch.nn import functional as F


def is_readout_probe_pair(source, goal, split_seed):
    key = f"{split_seed}:{source}:{goal}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 5 == 0


def make_goal_examples(trajectories, edges, horizon, split_seed):
    """Each row contains start, first action, immediate goal, achieved goal and span.

    Reserve one fifth of ordered portal pairs by stable hash for readout diagnostics.
    Both labels in a paired example must pass the training split.
    """
    if horizon < 1:
        raise ValueError("Replay goal horizon must be positive")
    train, probes = [], []
    for row in trajectories:
        transitions = row["transitions"]
        previous = None
        for source, action, target in transitions:
            if not 0 <= action < len(edges) or tuple(edges[action]) != (source, target):
                raise ValueError("Action and directed endpoints disagree")
            if previous is not None and source != previous:
                raise ValueError("Discontinuous macro replay segment")
            previous = target
        for i, (source, action, immediate) in enumerate(transitions):
            for span, (_, _, future) in enumerate(transitions[i:i+horizon], start=1):
                if future == source:
                    continue
                example = [source, action, immediate, future, span]
                if is_readout_probe_pair(source, future, split_seed):
                    probes.append(example)
                elif not is_readout_probe_pair(source, immediate, split_seed):
                    train.append(example)
    if not train or not probes:
        raise ValueError("Readout split requires nonempty training and probe sets")
    return train, probes


def fit_replay_goal_readout(model, train, *, mode, steps, batch_size, learning_rate, seed):
    """Optimize only W with legal-action softmax and matched minibatch index draws."""
    if mode not in {"one_step", "future_goal"}:
        raise ValueError("Unknown replay label")
    if min(steps, batch_size, learning_rate) <= 0:
        raise ValueError("Training parameters must be positive")
    rows = torch.tensor(train, dtype=torch.long, device=model.device)
    mask = torch.zeros((model.n_states, model.n_edges), dtype=torch.bool, device=model.device)
    for action, (source, _) in enumerate(model.edges):
        mask[source, action] = True
    gen = torch.Generator(device="cpu").manual_seed(seed)
    parameter = torch.nn.Parameter(model.W.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=learning_rate)
    history = []
    label = 2 if mode == "one_step" else 3
    for step in range(steps):
        index = torch.randint(len(train), (batch_size,), generator=gen).to(model.device)
        source, first_action, goal = rows[index, 0], rows[index, 1], rows[index, label]
        delta = model.Q[:, goal].T - model.Q[:, source].T
        logits = (delta @ parameter.T).masked_fill(~mask[source], -torch.inf)
        loss = F.cross_entropy(logits, first_action)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite replay readout loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1) % 50 == 0 or step+1 == steps:
            history.append({"step": step+1, "minibatch_loss_before_step": float(loss.detach())})
    model.W = parameter.detach()
    return {"mode": mode, "steps": steps, "batch_size": batch_size, "optimizer": "Adam",
            "learning_rate": learning_rate, "minibatch_seed": seed, "loss_history": history,
            "training_examples_drawn": steps*batch_size}


@torch.no_grad()
def readout_probe(model, rows):
    """Replay-action agreement on previously withheld multi-step portal pairs."""
    data = [r for r in rows if r[4] > 1]
    correct, total = 0, 0
    spans = Counter()
    for i in range(0, len(data), 256):
        batch = torch.tensor(data[i:i+256], device=model.device)
        source, goal = batch[:, 0], batch[:, 3]
        delta = model.Q[:, goal].T - model.Q[:, source].T
        sources = torch.tensor([s for s, _ in model.edges], device=model.device)
        scores = (delta @ model.W.T).masked_fill(source[:,None] != sources[None,:], -torch.inf)
        correct += int((scores.argmax(dim=1) == batch[:,1]).sum().item())
        total += len(batch)
        spans.update(r[4] for r in data[i:i+256])
    return {"replay_first_action_matches": correct, "replay_examples": total,
            "unique_pairs": len({(r[0],r[3]) for r in data}), "spans": dict(spans)}
