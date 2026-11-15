"""An iterative, nonnegative inverse of a fixed forward displacement matrix.

This solves a known convex minimum-energy flow formulation; it is not a claim
to invent flow optimization. The input is a forward matrix and displacement,
not a graph or shortest-path labels. Exact feasibility, a faithful forward
model and an injective state encoding are additional conditions for routing.
"""
from __future__ import annotations

from time import perf_counter
import numpy as np


class NonnegativeDisplacementInverse:
    def __init__(self, forward: np.ndarray, *, rcond: float = 1e-10):
        self.forward = np.asarray(forward, dtype=np.float64).copy()
        if self.forward.ndim != 2 or min(self.forward.shape) < 1 or not np.isfinite(self.forward).all() or not 0 < rcond < 1:
            raise ValueError("Forward model must be a finite nonempty matrix")
        started = perf_counter()
        u, singular, vh = np.linalg.svd(self.forward, full_matrices=False)
        keep = singular > singular[0] * rcond
        self.basis, self.singular = u[:, keep], singular[keep]
        self.operator = vh[keep]
        self.rank = int(keep.sum())
        self.setup_seconds = perf_counter() - started

    def solve(self, displacement: np.ndarray, *, tolerance: float = 1e-9,
              max_iterations: int = 10000) -> dict:
        """Accelerated gradient on the dual, whitened to unit Lipschitz bound.

        Primal: min .5||f||^2 subject to Df=delta, f>=0.
        Dual minimization: .5||relu(A.T y)||^2 - b.T y, with AA.T=I.
        Whitened constraints are equivalent only within the retained range.
        Outside-range targets are rejected, not silently projected away.
        A finite iteration limit does not establish infeasibility.
        """
        displacement = np.asarray(displacement, dtype=np.float64)
        if displacement.shape != (self.forward.shape[0],) or not np.isfinite(displacement).all():
            raise ValueError("Displacement does not match the forward model")
        if not 0 < tolerance < 1 or type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("Invalid numerical solve budget")
        started = perf_counter()
        coordinates = self.basis.T @ displacement
        outside = float(np.linalg.norm(displacement - self.basis @ coordinates))
        scale = max(1., float(np.linalg.norm(displacement)))
        result = {"converged": False, "rank": self.rank, "iterations": 0,
                  "outside_span_error": outside, "tolerance": tolerance,
                  "method": "accelerated_dual_projected_flow_with_SVD_whitening",
                  "additional_computation": "per_query_iterative_convex_optimization"}
        if outside > tolerance * scale:
            result.update(status="target_outside_retained_forward_span", seconds=perf_counter() - started,
                          flow=np.zeros(self.forward.shape[1]), dual_state=np.zeros(self.forward.shape[0]))
            return result
        if self.rank == 0:
            result.update(status="converged", converged=True, seconds=perf_counter() - started,
                          flow=np.zeros(self.forward.shape[1]), constraint_error=outside,
                          dual_state=np.zeros(self.forward.shape[0]),
                          scaled_constraint_error=0., duality_gap=0., energy=0.)
            return result
        b = coordinates / self.singular
        y = b.copy()
        accelerated = y.copy()
        momentum = 1.
        norm_b = max(1., float(np.linalg.norm(b)))
        status = "iteration_budget_exhausted"
        for iteration in range(1, max_iterations + 1):
            proposal = np.maximum(self.operator.T @ accelerated, 0.)
            gradient = self.operator @ proposal - b
            updated = accelerated - gradient
            flow = np.maximum(self.operator.T @ updated, 0.)
            residual = self.operator @ flow - b
            error = float(np.linalg.norm(residual))
            energy = .5 * float(flow @ flow)
            gap = float(flow @ flow - updated @ b)
            if error <= tolerance * norm_b and abs(gap) <= tolerance * max(1., 2 * energy):
                y = updated
                status = "converged"
                break
            next_momentum = (1. + np.sqrt(1. + 4. * momentum ** 2)) / 2.
            accelerated = updated + ((momentum - 1.) / next_momentum) * (updated - y)
            y, momentum = updated, next_momentum
        result.update(status=status, converged=status == "converged", iterations=iteration,
                      flow=flow,
                      dual_state=self.basis @ (y / self.singular),
                      scaled_constraint_error=error,
                      constraint_error=float(np.linalg.norm(self.forward @ flow - displacement)),
                      duality_gap=gap, energy=energy,
                      dual_matrix_vector_products=4 * iteration)
        result["seconds"] = perf_counter() - started
        return result
