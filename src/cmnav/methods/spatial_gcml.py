"""PyTorch adaptation of the official GCML grid-cell navigation mechanism.

The analytic grid code and finite-difference readout follow LH-cbicr/GCML,
``gcml_grid_cell.ipynb``, commit ff76859b71a2bc2056b50f5e052475351c007f76.
Upstream copyright and MIT license are retained in the project third-party
notice. This module implements model calculations, not obstacle handling,
trajectory sampling, or learned Q/V/G updates. Readout construction is a
calibration over a rectangular domain, not experience-based training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn


_SCHEMA = "cmnav.spatial_gcml.v1"
_ALGORITHM = "grid_cell_mean_finite_difference_readout_v1"
_SOURCE = {
    "repository": "https://github.com/LH-cbicr/GCML",
    "commit": "ff76859b71a2bc2056b50f5e052475351c007f76",
    "notebook": "gcml_grid_cell.ipynb",
    "notebook_sha256": "444bbb946b8f113be1df91f1abd953d7417af140822c3f55633a2b4d20995163",
}
_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _bounds(value: Sequence[float], name: str) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be (xmin, ymin, xmax, ymax)")
    result = tuple(_number(v, name) for v in value)
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError(f"{name} must have strictly increasing coordinate bounds")
    if not math.isfinite(result[2] - result[0]) or not math.isfinite(result[3] - result[1]):
        raise ValueError(f"{name} must have finite coordinate extents")
    return result


def _device(value: str | torch.device) -> torch.device:
    result = torch.device(value)
    if result.type not in {"cpu", "cuda"}:
        raise ValueError("SpatialGCML supports only explicit cpu or cuda devices")
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback is applied")
        index = torch.cuda.current_device() if result.index is None else result.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {index} is unavailable")
    return result


@dataclass(frozen=True)
class SpatialGCMLConfig:
    """Grid-code generation; distances and scales share one coordinate unit.

    Navigation retains ``ceil(n_grid_cells * retained_fraction)`` cells with
    the largest scales. This defines rounding for pool sizes other than the
    upstream default of 1000 cells with its largest 10 percent retained.
    """

    n_grid_cells: int = 1000
    retained_fraction: float = 0.1
    scale_min: float = 0.02
    scale_max: float = 8.0
    phase_bounds: tuple[float, float, float, float] = (0., 0., 4., 4.)
    seed: int = 0
    dtype: str = "float64"

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_grid_cells", _integer(self.n_grid_cells, "n_grid_cells", 1))
        object.__setattr__(self, "seed", _integer(self.seed, "seed"))
        if self.seed > 2**64 - 1:
            raise ValueError("seed must fit an unsigned 64-bit integer")
        for name in ("retained_fraction", "scale_min", "scale_max"):
            object.__setattr__(self, name, _number(getattr(self, name), name))
        if not 0 < self.retained_fraction <= 1:
            raise ValueError("retained_fraction must be in (0, 1]")
        if not 0 < self.scale_min < self.scale_max:
            raise ValueError("scales require 0 < scale_min < scale_max")
        object.__setattr__(self, "phase_bounds", _bounds(self.phase_bounds, "phase_bounds"))
        if not isinstance(self.dtype, str) or self.dtype not in _DTYPES:
            raise ValueError("dtype must be float32 or float64")

    @property
    def retained_count(self) -> int:
        return math.ceil(self.n_grid_cells * self.retained_fraction)


class SpatialGCML(nn.Module):
    """Analytic spatial encoding and four-basis goal-directed readout.

    ``W`` has shape ``[retained_count, 4]`` in Up/Down/Left/Right order.
    Scores are not normalized or perturbed here. Their opposing differences
    give a continuous two-dimensional velocity; a planner supplies noise,
    geometric constraints, integration, and stopping rules.

    Initialization uses a private CPU generator and does not consume the
    global PyTorch RNG. Numerical model state is registered as buffers; ``to``
    moves it using normal ``nn.Module`` semantics. The exact calibration domain
    remains Python metadata so casting float64 buffers to float32 cannot alter
    the map identity. No parameters are optimized.
    """

    def __init__(
        self, config: SpatialGCMLConfig = SpatialGCMLConfig(),
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if not isinstance(config, SpatialGCMLConfig):
            raise TypeError("config must be SpatialGCMLConfig")
        self.config = config
        target = _device(device)
        dtype = _DTYPES[config.dtype]
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        n = config.n_grid_cells
        scales = torch.rand(n, generator=generator, dtype=dtype, device="cpu")
        scales = config.scale_min + (config.scale_max - config.scale_min) * scales
        phases = torch.rand((n, 2), generator=generator, dtype=dtype, device="cpu")
        lower = torch.tensor(config.phase_bounds[:2], dtype=dtype, device="cpu")
        upper = torch.tensor(config.phase_bounds[2:], dtype=dtype, device="cpu")
        phases = lower + (upper - lower) * phases
        orientations = torch.rand(n, generator=generator, dtype=dtype, device="cpu") * (math.pi / 3)
        retained = torch.argsort(scales, descending=True, stable=True)[:config.retained_count]
        self.register_buffer("scales", scales)
        self.register_buffer("phases", phases)
        self.register_buffer("orientations", orientations)
        self.register_buffer("retained_indices", retained)
        self.register_buffer("W", torch.zeros((config.retained_count, 4), dtype=dtype, device="cpu"))
        self.register_buffer("_calibration_grid_resolution", torch.tensor(0, dtype=torch.int64, device="cpu"))
        self._calibration_bounds_value: tuple[float, float, float, float] | None = None
        self._validate_state(config, self.state_dict(), None)
        self.to(target)

    @property
    def device(self) -> torch.device:
        return self.scales.device

    @property
    def dtype(self) -> torch.dtype:
        return self.scales.dtype

    @property
    def retained_count(self) -> int:
        return self.config.retained_count

    @property
    def is_calibrated(self) -> bool:
        return self.calibration_resolution >= 2

    @property
    def calibration_resolution(self) -> int:
        return int(self._calibration_grid_resolution.item())

    @property
    def calibration_bounds(self) -> tuple[float, float, float, float] | None:
        return self._calibration_bounds_value

    @property
    def source_metadata(self) -> dict[str, str]:
        return dict(_SOURCE)

    def _input(self, values: Any, width: int, name: str) -> torch.Tensor:
        if isinstance(values, torch.Tensor) and (values.is_complex() or values.dtype == torch.bool):
            raise ValueError(f"{name} must contain real coordinates or scores")
        try:
            tensor = torch.as_tensor(values, device=self.device, dtype=self.dtype)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must contain real numeric values") from error
        if tensor.ndim < 1 or tensor.shape[-1] != width:
            raise ValueError(f"{name} must have shape [..., {width}]")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{name} must contain only finite values")
        return tensor

    def encode(self, positions: Any) -> torch.Tensor:
        """Encode known continuous positions as ``[..., retained_count]``."""
        positions = self._input(positions, 2, "positions")
        idx = self.retained_indices
        delta = positions.unsqueeze(-2) - self.phases[idx]
        angle = self.orientations[idx]
        c, s = angle.cos(), angle.sin()
        x = c * delta[..., 0] - s * delta[..., 1]
        y = s * delta[..., 0] + c * delta[..., 1]
        projections = torch.stack((x, .5 * x + math.sqrt(3) / 2 * y,
                                   -.5 * x + math.sqrt(3) / 2 * y), dim=-1)
        frequency = (4 * math.pi / math.sqrt(3)) / self.scales[idx]
        encoded = (2 / 3) * (projections * frequency.unsqueeze(-1)).cos().sum(dim=-1)
        if not bool(torch.isfinite(encoded).all().item()):
            raise FloatingPointError("grid-cell encoding overflowed for the supplied coordinates")
        return encoded

    def goal_scores(self, current_positions: Any, goal_positions: Any) -> torch.Tensor:
        """Return raw Up/Down/Left/Right scores with broadcastable batches."""
        if not self.is_calibrated:
            raise RuntimeError("calibrate_readout must be called before goal_scores")
        current = self.encode(current_positions)
        goal = self.encode(goal_positions)
        scores = (goal - current) @ self.W
        if not bool(torch.isfinite(scores).all().item()):
            raise FloatingPointError("spatial GCML produced nonfinite goal scores")
        return scores

    def scores_to_velocity(self, scores: Any) -> torch.Tensor:
        """Opposing-score differences give unit velocity, or zero at a tie."""
        scores = self._input(scores, 4, "scores")
        vector = torch.stack((scores[..., 3] - scores[..., 2],
                              scores[..., 0] - scores[..., 1]), dim=-1)
        if not bool(torch.isfinite(vector).all().item()):
            raise FloatingPointError("opposing score differences overflowed")
        maximum = vector.abs().amax(dim=-1, keepdim=True)
        scaled = vector / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        length = scaled.square().sum(dim=-1, keepdim=True).sqrt()
        return scaled / torch.where(length > 0, length, torch.ones_like(length))

    @torch.no_grad()
    def calibrate_readout(
        self, bounds: Sequence[float], resolution: int = 50, batch_size: int = 1024,
    ) -> dict[str, Any]:
        """Average forward finite differences over the full rectangular mesh.

        Bounds are ``(xmin, ymin, xmax, ymax)``. Every mesh point contributes,
        including points inside obstacles: the readout contains no obstacle
        geometry or availability labels. Batching limits encoder working
        memory but does not change the calibration sample set.
        """
        bounds = _bounds(bounds, "calibration bounds")
        resolution = _integer(resolution, "resolution", 2)
        batch_size = _integer(batch_size, "batch_size", 1)
        xs = torch.linspace(bounds[0], bounds[2], resolution, device=self.device, dtype=self.dtype)
        ys = torch.linspace(bounds[1], bounds[3], resolution, device=self.device, dtype=self.dtype)
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        if not bool((torch.isfinite(dx) & torch.isfinite(dy) & (dx > 0) & (dy > 0)).item()):
            raise ValueError("calibration grid spacing is not positive and finite in model dtype")
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        points = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
        embedding = torch.empty((len(points), self.retained_count), device=self.device, dtype=self.dtype)
        for start in range(0, len(points), batch_size):
            embedding[start:start + batch_size] = self.encode(points[start:start + batch_size])
        embedding = embedding.reshape(resolution, resolution, self.retained_count)
        derivative_x = ((embedding[:, 1:] - embedding[:, :-1]) / dx).mean(dim=(0, 1))
        derivative_y = ((embedding[1:] - embedding[:-1]) / dy).mean(dim=(0, 1))
        readout = torch.stack((derivative_y, -derivative_y, -derivative_x, derivative_x), dim=-1)
        if not bool(torch.isfinite(readout).all().item()):
            raise FloatingPointError("finite-difference calibration produced nonfinite weights")
        domain = torch.tensor(bounds, device=self.device, dtype=self.dtype)
        _bounds(domain.cpu().tolist(), "calibration bounds in model dtype")
        self.W.copy_(readout)
        self._calibration_bounds_value = bounds
        self._calibration_grid_resolution.fill_(resolution)
        return {"bounds": list(self.calibration_bounds), "resolution": resolution,
                "sample_count": resolution**2, "differences_per_axis": resolution * (resolution - 1),
                "retained_count": self.retained_count, "method": _ALGORITHM}

    def _calibration_metadata(self) -> dict[str, Any] | None:
        if not self.is_calibrated:
            return None
        return {"bounds": list(self.calibration_bounds), "resolution": self.calibration_resolution}

    @staticmethod
    def _validate_state(
        config: SpatialGCMLConfig, state: Any, calibration: Any,
    ) -> None:
        n, k = config.n_grid_cells, config.retained_count
        shapes = {"scales": (n,), "phases": (n, 2), "orientations": (n,),
                  "retained_indices": (k,), "W": (k, 4),
                  "_calibration_grid_resolution": ()}
        if not isinstance(state, Mapping) or set(state) != set(shapes):
            raise ValueError("checkpoint model buffers do not match the spatial GCML schema")
        for name, shape in shapes.items():
            tensor = state[name]
            dtype = torch.int64 if name in {"retained_indices", "_calibration_grid_resolution"} else _DTYPES[config.dtype]
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise ValueError(f"checkpoint {name} must be a dense tensor")
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(f"checkpoint {name} shape or dtype disagrees with config")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"checkpoint {name} contains nonfinite values")
        scales, phases, angles = state["scales"], state["phases"], state["orientations"]
        lower = torch.tensor(config.phase_bounds[:2], dtype=phases.dtype, device=phases.device)
        upper = torch.tensor(config.phase_bounds[2:], dtype=phases.dtype, device=phases.device)
        if not bool(((scales >= config.scale_min) & (scales <= config.scale_max)).all().item()):
            raise ValueError("checkpoint scales lie outside configured bounds")
        if not bool(((phases >= lower) & (phases <= upper)).all().item()):
            raise ValueError("checkpoint phases lie outside configured bounds")
        if not bool(((angles >= 0) & (angles <= math.pi / 3)).all().item()):
            raise ValueError("checkpoint orientations lie outside [0, pi/3]")
        expected = torch.argsort(scales, descending=True, stable=True)[:k]
        if not torch.equal(state["retained_indices"], expected):
            raise ValueError("checkpoint retained indices do not select the configured largest scales")
        weights = state["W"]
        if not torch.equal(weights[:, 0], -weights[:, 1]) or not torch.equal(weights[:, 2], -weights[:, 3]):
            raise ValueError("checkpoint W violates the opposing-direction readout definition")
        resolution = int(state["_calibration_grid_resolution"].item())
        if resolution == 0:
            if calibration is not None or bool(weights.count_nonzero().item()):
                raise ValueError("uncalibrated checkpoint must have zero readout and no calibration domain")
        else:
            _integer(resolution, "checkpoint calibration resolution", 2)
            if not isinstance(calibration, dict) or set(calibration) != {"bounds", "resolution"}:
                raise ValueError("checkpoint calibration metadata is missing or malformed")
            bounds = _bounds(calibration["bounds"], "checkpoint calibration metadata bounds")
            numeric_bounds = torch.tensor(bounds, dtype=_DTYPES[config.dtype], device="cpu").tolist()
            _bounds(numeric_bounds, "checkpoint calibration bounds in model dtype")
            recorded_resolution = _integer(calibration["resolution"], "checkpoint calibration metadata resolution", 2)
            if recorded_resolution != resolution:
                raise ValueError("checkpoint calibration metadata disagrees with model buffers")

    def save(self, path: str | Path) -> None:
        """Save a weights-only-compatible checkpoint; never overwrite a file."""
        dtype_name = next((name for name, dtype in _DTYPES.items() if dtype == self.dtype), None)
        if dtype_name is None:
            raise ValueError("only float32 or float64 spatial GCML checkpoints are supported")
        config = replace(self.config, dtype=dtype_name)
        state = {name: tensor.detach().cpu().clone() for name, tensor in self.state_dict().items()}
        calibration = self._calibration_metadata()
        self._validate_state(config, state, calibration)
        payload = {"schema": _SCHEMA, "algorithm": _ALGORITHM, "config": asdict(config),
                   "state": state, "calibration": calibration, "source": dict(_SOURCE)}
        path = Path(path)
        # Exclusive creation prevents accidental replacement of a prior run.
        with path.open("xb") as stream:
            try:
                torch.save(payload, stream)
            except BaseException:
                path.unlink(missing_ok=True)
                raise

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> SpatialGCML:
        """Load only tensors/basic types, validate on CPU, then move explicitly."""
        target = _device(device)
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        keys = {"schema", "algorithm", "config", "state", "calibration", "source"}
        if not isinstance(payload, dict) or set(payload) != keys:
            raise ValueError("invalid spatial GCML checkpoint structure")
        if payload["schema"] != _SCHEMA or payload["algorithm"] != _ALGORITHM:
            raise ValueError("unsupported spatial GCML checkpoint schema or algorithm")
        if payload["source"] != _SOURCE:
            raise ValueError("checkpoint reference source does not match the pinned implementation")
        raw_config = payload["config"]
        if not isinstance(raw_config, dict) or set(raw_config) != {field.name for field in fields(SpatialGCMLConfig)}:
            raise ValueError("checkpoint configuration fields do not match SpatialGCMLConfig")
        config = SpatialGCMLConfig(**raw_config)
        cls._validate_state(config, payload["state"], payload["calibration"])
        model = cls(config=config, device="cpu")
        model.load_state_dict(payload["state"], strict=True)
        if payload["calibration"] is not None:
            model._calibration_bounds_value = _bounds(payload["calibration"]["bounds"], "calibration bounds")
        return model.to(target)
