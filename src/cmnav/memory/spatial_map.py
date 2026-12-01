"""Explicit known geometry for continuous, two-dimensional planning diagnostics.

Coordinates use one consistent caller-defined distance unit. This map is geometry
input, not learned spatial memory or a simulator query interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from numbers import Real
from typing import Any, ClassVar, Iterable, Mapping, Sequence, Tuple


Point = Tuple[float, float]
Rectangle = Tuple[float, float, float, float]


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, not {type(value).__name__}")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return 0.0 if result == 0.0 else result


def _coordinates(value: Iterable[float], count: int, name: str) -> Tuple[float, ...]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must contain exactly {count} coordinates")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain exactly {count} coordinates") from exc
    if len(values) != count:
        raise ValueError(f"{name} must contain exactly {count} coordinates")
    return tuple(_finite_number(item, f"{name}[{i}]") for i, item in enumerate(values))


def _point(value: Sequence[float], name: str = "point") -> Point:
    x, y = _coordinates(value, 2, name)
    return x, y


def _rectangle(value: Sequence[float], name: str) -> Rectangle:
    xmin, ymin, xmax, ymax = _coordinates(value, 4, name)
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"{name} requires xmin < xmax and ymin < ymax")
    return xmin, ymin, xmax, ymax


def _inside(point: Point, rectangle: Rectangle) -> bool:
    x, y = point
    xmin, ymin, xmax, ymax = rectangle
    return xmin <= x <= xmax and ymin <= y <= ymax


def _segment_intersects(start: Point, end: Point, rectangle: Rectangle) -> bool:
    """Closed-segment/closed-rectangle slab intersection, including tangencies."""
    first, last = 0.0, 1.0
    for axis in (0, 1):
        origin, target = start[axis], end[axis]
        lower, upper = rectangle[axis], rectangle[axis + 2]
        if max(origin, target) < lower or min(origin, target) > upper:
            return False
        if origin == target:
            continue
        direction = target - origin
        near, far = lower - origin, upper - origin
        # Avoid overflow when subtracting extreme but finite coordinates.
        if not all(math.isfinite(value) for value in (direction, near, far)):
            scale = max(abs(origin), abs(target), abs(lower), abs(upper))
            direction = target / scale - origin / scale
            near, far = lower / scale - origin / scale, upper / scale - origin / scale
        enter, leave = near / direction, far / direction
        if enter > leave:
            enter, leave = leave, enter
        first, last = max(first, enter), min(last, leave)
        if first > last:
            return False
    return True


@dataclass(frozen=True)
class RectangleSpatialMap:
    """Immutable rectangular workspace with closed rectangular obstacles.

    All rectangles use ``(xmin, ymin, xmax, ymax)``. Clearance insets the outer
    boundary and expands each obstacle on both axes: conservative L-infinity
    padding, not a rounded Euclidean offset. Touching an obstacle is blocked;
    touching the inset outer boundary is allowed. Obstacles may overlap or extend
    beyond the workspace. Map queries inspect complete segments without sampling.

    Malformed, Boolean or nonfinite geometry/points raise ``ValueError``;
    well-formed occupied or out-of-bounds points return ``False``.
    """

    schema: ClassVar[str] = "cmnav.rectangle_spatial_map.v1"
    bounds: Rectangle
    obstacles: Tuple[Rectangle, ...] = ()
    clearance: float = 0.0
    _free_bounds: Rectangle = field(init=False, repr=False)
    _blocked_rectangles: Tuple[Rectangle, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        bounds = _rectangle(self.bounds, "bounds")
        clearance = _finite_number(self.clearance, "clearance")
        if clearance < 0.0:
            raise ValueError("clearance must be nonnegative")
        if isinstance(self.obstacles, (str, bytes, Mapping)):
            raise ValueError("obstacles must be an iterable of rectangles")
        try:
            obstacle_values = tuple(self.obstacles)
        except TypeError as exc:
            raise ValueError("obstacles must be an iterable of rectangles") from exc
        obstacles = tuple(
            _rectangle(value, f"obstacles[{i}]") for i, value in enumerate(obstacle_values)
        )
        xmin, ymin, xmax, ymax = bounds
        free_bounds = _rectangle(
            (xmin + clearance, ymin + clearance, xmax - clearance, ymax - clearance),
            "bounds after clearance",
        )
        blocked_rectangles = tuple(
            _rectangle(
                (x0 - clearance, y0 - clearance, x1 + clearance, y1 + clearance),
                f"obstacles[{i}] after clearance",
            )
            for i, (x0, y0, x1, y1) in enumerate(obstacles)
        )
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "obstacles", obstacles)
        object.__setattr__(self, "clearance", clearance)
        object.__setattr__(self, "_free_bounds", free_bounds)
        object.__setattr__(self, "_blocked_rectangles", blocked_rectangles)

    def contains(self, point: Sequence[float]) -> bool:
        """Whether a valid continuous point lies in free space."""
        position = _point(point)
        return _inside(position, self._free_bounds) and not any(
            _inside(position, obstacle) for obstacle in self._blocked_rectangles
        )

    def segment_is_free(self, start: Sequence[float], end: Sequence[float]) -> bool:
        """Check the entire straight segment, including both endpoints."""
        start_point, end_point = _point(start, "start"), _point(end, "end")
        if not self.contains(start_point) or not self.contains(end_point):
            return False
        # The inset outer rectangle is convex, so free endpoints stay within it.
        return not any(
            _segment_intersects(start_point, end_point, obstacle)
            for obstacle in self._blocked_rectangles
        )

    def path_is_free(self, points: Iterable[Sequence[float]]) -> bool:
        """Check a polyline; empty paths are invalid, free singletons are valid."""
        positions = tuple(_point(point, f"points[{i}]") for i, point in enumerate(points))
        if not positions:
            return False
        return self.contains(positions[0]) and all(
            self.segment_is_free(start, end) for start, end in zip(positions, positions[1:])
        )

    def path_length(self, points: Iterable[Sequence[float]]) -> float:
        """Euclidean polyline length, independent of obstacle validity."""
        positions = tuple(_point(point, f"points[{i}]") for i, point in enumerate(points))
        return math.fsum(math.dist(start, end) for start, end in zip(positions, positions[1:]))

    def to_dict(self) -> dict:
        """Return independent JSON-compatible geometry and protocol identity."""
        return {
            "schema": self.schema,
            "bounds": list(self.bounds),
            "obstacles": [list(obstacle) for obstacle in self.obstacles],
            "clearance": self.clearance,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RectangleSpatialMap:
        """Load the exact schema without silently discarding unknown fields."""
        if not isinstance(payload, Mapping):
            raise ValueError("spatial map payload must be a mapping")
        if set(payload) != {"schema", "bounds", "obstacles", "clearance"}:
            raise ValueError("spatial map fields must be schema, bounds, obstacles and clearance")
        if payload["schema"] != cls.schema:
            raise ValueError(f"unsupported spatial map schema: {payload['schema']!r}")
        return cls(payload["bounds"], payload["obstacles"], payload["clearance"])

    @property
    def fingerprint(self) -> str:
        """SHA-256 of canonical serialized geometry; obstacle order is retained."""
        content = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
