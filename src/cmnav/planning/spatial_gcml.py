"""Bounded continuous rollouts using grid-cell scores and explicit known geometry.

The model supplies directional scores, not graph edges or robot commands. This
planner integrates continuous coordinates and returns a complete spatial path.
Candidate sampling/selection is a CMNav extension to the official GCML spatial
demonstration. Geometry-assisted sliding follows its ordering, with zero moves
excluded and all proposed segments checked by the shared map implementation.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any, Sequence

import numpy as np
import torch

from cmnav.memory.spatial_map import RectangleSpatialMap
from cmnav.methods.spatial_gcml import SpatialGCML


@dataclass(frozen=True)
class SpatialPlanConfig:
    """Budgets count proposed integration steps, including blocked/stationary ones.

    Noise has absolute score units, as in the reference notebook. It is not
    comparable to noise in an L2-normalized discrete GCML planner. Every candidate
    has its own seed stream, preserving noise prefixes when candidate count changes.
    Floating-point paths need not be bit-identical across devices or batch sizes.
    """

    candidate_count: int = 16
    max_steps: int = 2000
    step_size: float = 0.05
    goal_tolerance: float = 0.1
    noise_std: float = 30.0
    seed: int = 0
    stall_steps: int = 40
    allow_sliding: bool = True
    shorten_factors: tuple[float, ...] = (0.5, 0.25, 0.1)
    record_trace: bool = True

    def __post_init__(self) -> None:
        for name in ("candidate_count", "max_steps", "stall_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("step_size", "goal_tolerance", "noise_std"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
            if value < 0 or (name != "noise_std" and value == 0):
                raise ValueError(f"invalid {name}: {value}")
        for name in ("allow_sliding", "record_trace"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        try:
            factors = tuple(self.shorten_factors)
        except TypeError as exc:
            raise ValueError("shorten_factors must be a sequence") from exc
        if any(isinstance(f, bool) or not isinstance(f, Real) or
               not math.isfinite(f) or not 0 < f < 1 for f in factors):
            raise ValueError("shorten_factors must contain finite numbers in (0, 1)")
        if any(a <= b for a, b in zip(factors, factors[1:])):
            raise ValueError("shorten_factors must be strictly decreasing")
        object.__setattr__(self, "shorten_factors", tuple(float(f) for f in factors))


@dataclass(frozen=True)
class SpatialPlanResult:
    """A successful path, or an empty path accompanied by failed candidates.

    A failed search does not establish geometric unreachability. The selected
    endpoint is the actual integrated position within tolerance, never a snapped
    or teleported goal coordinate. All candidate paths remain available for audit.
    """

    status: str
    path: list[list[float]]
    selected_candidate_id: int | None
    start: list[float]
    goal: list[float]
    seed: int
    map_fingerprint: str
    config: dict[str, Any]
    candidates: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            schema="cmnav.spatial_plan.v1",
            method="grid_cell_gcml_geometry_assisted",
            action_basis=["up", "down", "left", "right"],
            candidate_status_counts=dict(Counter(c["status"] for c in self.candidates)),
            total_proposals=sum(c["steps"] for c in self.candidates),
            proposal_budget=self.config["candidate_count"] * self.config["max_steps"],
            goal_acceptance="euclidean_tolerance_and_free_endpoint_goal_segment",
            selection_rule="shortest_complete_polyline_then_steps_then_candidate_id",
        )
        return result


class SpatialGCMLPlanner:
    """Local planner accepting continuous start/goal positions for future hierarchy.

    Both positions and the full obstacle layout are supplied. There is no learned
    affordance G, oracle shortest path, node snapping, or persistent per-task model
    update here. Model scores are batched on its explicit device; geometry and
    independent Gaussian random streams run on the CPU.
    """

    def __init__(self, model: SpatialGCML, spatial_map: RectangleSpatialMap,
                 config: SpatialPlanConfig = SpatialPlanConfig()) -> None:
        if not model.is_calibrated:
            raise ValueError("spatial model must be calibrated before planning")
        if tuple(model.calibration_bounds) != spatial_map.bounds:
            raise ValueError("map bounds differ from the model calibration domain")
        self.model = model
        self.spatial_map = spatial_map
        self.config = config

    def _advance(self, position: np.ndarray, displacement: np.ndarray
                 ) -> tuple[np.ndarray, str, int]:
        """Full step, axis slides, then shortened full steps; count rejections."""
        if not np.any(displacement):
            return position.copy(), "stationary", 0
        proposals = [(displacement, "full")]
        if self.config.allow_sliding:
            proposals.extend([
                (np.array([displacement[0], 0.0]), "slide_x"),
                (np.array([0.0, displacement[1]]), "slide_y"),
            ])
        proposals.extend((displacement * f, f"shorten_{f:g}")
                         for f in self.config.shorten_factors)
        rejected = 0
        for offset, kind in proposals:
            candidate = position + offset
            if np.array_equal(candidate, position):
                continue  # A zero slide must not suppress a useful alternative.
            if not np.isfinite(candidate).all():
                raise FloatingPointError("nonfinite spatial integration result")
            if self.spatial_map.segment_is_free(position, candidate):
                return candidate, kind, rejected
            rejected += 1
        return position.copy(), "blocked", rejected

    def _goal_reached(self, position: np.ndarray, goal: np.ndarray) -> bool:
        # A metric ball can cross a thin wall. Require the endpoint and goal to
        # share a visible free neighborhood; do not append this connector.
        return (math.dist(position, goal) <= self.config.goal_tolerance and
                self.spatial_map.segment_is_free(position, goal))

    @torch.no_grad()
    def plan(self, start: Sequence[float], goal: Sequence[float], *,
             seed: int | None = None) -> SpatialPlanResult:
        """Generate bounded candidates, preserving the full diagnostic experience."""
        if not self.spatial_map.contains(start) or not self.spatial_map.contains(goal):
            raise ValueError("start and goal must both lie in free space")
        actual_seed = self.config.seed if seed is None else seed
        if type(actual_seed) is not int or actual_seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        start_array, goal_array = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        count = self.config.candidate_count
        positions = np.repeat(start_array[None, :], count, axis=0)
        rngs = [np.random.default_rng(np.random.SeedSequence([actual_seed, i]))
                for i in range(count)]
        already_reached = self._goal_reached(start_array, goal_array)
        candidates = [dict(
            candidate_id=i, seed_entropy=[actual_seed, i],
            status="reached_goal" if already_reached else "active",
            path=[start_array.tolist()], trace=[], steps=0,
            geometry_rejections=0, full_step_blocked=0, stationary_steps=0,
            slide_steps=0, shortened_steps=0, consecutive_stationary=0,
        ) for i in range(count)]

        for step in range(self.config.max_steps):
            active = [i for i, c in enumerate(candidates) if c["status"] == "active"]
            if not active:
                break
            raw = self.model.goal_scores(positions[active], goal_array)
            if not torch.isfinite(raw).all().item():
                raise FloatingPointError("nonfinite spatial model scores")
            noise = np.stack([rngs[i].normal(0.0, self.config.noise_std, 4) for i in active])
            noisy = raw + torch.as_tensor(noise, device=raw.device, dtype=raw.dtype)
            velocities = self.model.scores_to_velocity(noisy).detach().cpu().numpy()
            raw_values = raw.detach().cpu().numpy()
            noisy_values = noisy.detach().cpu().numpy()
            if not np.isfinite(velocities).all() or not np.isfinite(noisy_values).all():
                raise FloatingPointError("nonfinite spatial rollout direction")
            for row, i in enumerate(active):
                candidate = candidates[i]
                previous = positions[i].copy()
                next_position, kind, rejected = self._advance(
                    previous, velocities[row] * self.config.step_size)
                positions[i] = next_position
                stationary = np.array_equal(previous, next_position)
                candidate["path"].append(next_position.tolist())
                candidate["steps"] += 1
                candidate["geometry_rejections"] += rejected
                candidate["full_step_blocked"] += int(rejected > 0)
                candidate["stationary_steps"] += int(stationary)
                candidate["slide_steps"] += int(kind.startswith("slide_"))
                candidate["shortened_steps"] += int(kind.startswith("shorten_"))
                candidate["consecutive_stationary"] = (
                    candidate["consecutive_stationary"] + 1 if stationary else 0)
                distance = float(np.linalg.norm(next_position - goal_array))
                if self.config.record_trace:
                    candidate["trace"].append(dict(
                        step=step, position=previous.tolist(),
                        raw_scores=raw_values[row].tolist(), noise=noise[row].tolist(),
                        noisy_scores=noisy_values[row].tolist(),
                        velocity=velocities[row].tolist(),
                        proposed_position=(previous + velocities[row] * self.config.step_size).tolist(),
                        next_position=next_position.tolist(), geometry_mode=kind,
                        rejected_segments=rejected, distance_to_goal=distance,
                    ))
                if self._goal_reached(next_position, goal_array):
                    candidate["status"] = "reached_goal"
                elif candidate["consecutive_stationary"] >= self.config.stall_steps:
                    candidate["status"] = "stalled"

        for candidate in candidates:
            if candidate["status"] == "active":
                candidate["status"] = "depth_exhausted"
            candidate["length"] = self.spatial_map.path_length(candidate["path"])
            candidate["endpoint_distance"] = math.dist(candidate["path"][-1], goal_array)
            candidate.pop("consecutive_stationary")
        successful = [c for c in candidates if c["status"] == "reached_goal"]
        selected = min(successful, key=lambda c: (c["length"], c["steps"], c["candidate_id"])) if successful else None
        return SpatialPlanResult(
            status="success" if selected is not None else "no_candidate",
            path=deepcopy(selected["path"]) if selected is not None else [],
            selected_candidate_id=selected["candidate_id"] if selected is not None else None,
            start=start_array.tolist(), goal=goal_array.tolist(), seed=actual_seed,
            map_fingerprint=self.spatial_map.fingerprint, config=asdict(self.config),
            candidates=candidates,
        )
