"""A declared CML-style state-conditioned increment and inverse-action probe.

Frozen PCA visual states replace a discrete Q lookup. Each primitive action
has a linear increment conditioned on the current visual state and history.
Local residual updates fit increments and an inverse readout; this is an
extension probe, not the original per-edge-vector CML or a full visual CML.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch


def fit_visual_projection(features, dimension):
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    _, singular, vectors = np.linalg.svd(features - mean, full_matrices=False)
    dimension = min(dimension, len(singular))
    scales = np.maximum(singular[:dimension] / np.sqrt(max(1, len(features) - 1)), 1e-3)
    return {"mean": mean.astype(np.float32), "basis": vectors[:dimension].astype(np.float32),
            "scales": scales.astype(np.float32), "fit_rows": len(features)}


def project_visual(features, projection):
    return ((np.asarray(features) - projection["mean"]) @ projection["basis"].T / projection["scales"]).astype(np.float32)


class ContextualTransitionLearner:
    def __init__(self, dimension, *, seed, device="cpu"):
        self.dimension, self.device = dimension, torch.device(device)
        generator = torch.Generator().manual_seed(seed)
        self.forward = (.01 * torch.randn((3, dimension, 2 * dimension + 1), generator=generator)).to(self.device)
        self.inverse = (.01 * torch.randn((3, dimension), generator=generator)).to(self.device)
        self.seed = seed
        self.initial_forward = self.forward.clone()

    def inputs(self, states, history):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        history = torch.as_tensor(history, dtype=torch.float32, device=self.device)
        return states, torch.cat([states, history, torch.ones((len(states), 1), device=self.device)], dim=1)

    @torch.no_grad()
    def fit(self, states, history, transitions, *, epochs=80, batch_size=128, rate=.05, ridge=.001):
        states, inputs = self.inputs(states, history)
        transitions = torch.as_tensor(transitions, dtype=torch.long, device=self.device)
        generator = torch.Generator().manual_seed(self.seed + 100)
        records, started = [], perf_counter()
        for epoch in range(epochs):
            order = torch.randperm(len(transitions), generator=generator).to(self.device)
            for begin in range(0, len(order), batch_size):
                batch = transitions[order[begin:begin + batch_size]]
                source, action, target = batch[:, 0], batch[:, 1], batch[:, 2]
                difference = states[target] - states[source]
                for primitive in range(3):
                    selected = action == primitive
                    if selected.any():
                        features = inputs[source[selected]]
                        residual = difference[selected] - features @ self.forward[primitive].T
                        effective = min(rate, 1.8 / max(float(features.square().sum(dim=1).mean()), 1e-8))
                        self.forward[primitive] += effective * (residual.T @ features / len(features) - ridge * self.forward[primitive])
                desired = torch.nn.functional.one_hot(action, 3).float()
                residual = desired - difference @ self.inverse.T
                effective = min(rate, 1.8 / max(float(difference.square().sum(dim=1).mean()), 1e-8))
                self.inverse += effective * (residual.T @ difference / len(difference) - ridge * self.inverse)
            diagnostics = self.diagnostics(states, inputs, transitions)
            records.append({"epoch": epoch + 1, **diagnostics})
        return {"epochs": epochs, "transitions_per_epoch": len(transitions), "seed": self.seed,
                "seconds": perf_counter() - started, "history": records,
                "parameters": self.forward.numel() + self.inverse.numel(),
                "mechanism": "state_and_history_conditioned_primitive_increment_local_delta_rule;frozen_PCA_visual_state"}

    @torch.no_grad()
    def diagnostics(self, states, inputs, transitions):
        source, actions, target = transitions[:, 0], transitions[:, 1], transitions[:, 2]
        difference = states[target] - states[source]
        prediction = torch.bmm(self.forward[actions], inputs[source].unsqueeze(-1)).squeeze(-1)
        return {"forward_mse": float((difference - prediction).square().mean()),
                "zero_increment_mse": float(difference.square().mean()),
                "inverse_action_accuracy": float(((difference @ self.inverse.T).argmax(dim=1) == actions).float().mean())}

    @torch.no_grad()
    def signatures(self, states, history, *, trained=True):
        states, inputs = self.inputs(states, history)
        weights = self.forward if trained else self.initial_forward
        successors = states[:, None, :] + torch.einsum('afi,ni->naf', weights, inputs)
        return torch.nn.functional.normalize(successors.flatten(start_dim=1), dim=1).cpu().numpy()

    def save(self, path, projection):
        torch.save({"schema": "cmnav.contextual_transition_probe.v1", "dimension": self.dimension, "seed": self.seed,
                    "forward": self.forward.cpu(), "inverse": self.inverse.cpu(), "initial_forward": self.initial_forward.cpu(),
                    "projection": {key: torch.as_tensor(value) if isinstance(value, np.ndarray) else value for key, value in projection.items()}}, path)
