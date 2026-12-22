"""Shoebox room and image-source reflection paths."""
from __future__ import annotations
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Protocol
import numpy as np
from .pose import RigidPose

class SceneLike(Protocol):
    """Minimum room interface required by the image-source path solver."""

    width: float
    height: float
    depth: float
    origin: np.ndarray
    wall_absorption: float

    @property
    def bounds(self) -> np.ndarray: ...


@dataclass(frozen=True)
class ShoeboxRoom:
    """Left-handed room frame: X right, Y up, Z forward from the camera."""

    width: float = 5.0
    height: float = 4.0
    depth: float = 3.0
    origin: np.ndarray = field(
        default_factory=lambda: np.asarray([0.0, 0.0, 0.0])
    )
    wall_absorption: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(self, "origin", np.asarray(self.origin, dtype=float))

    @property
    def bounds(self) -> np.ndarray:
        """Return minimum and maximum room coordinates as a 2 x 3 array."""

        half = np.asarray([self.width / 2.0, self.height / 2.0, self.depth / 2.0])
        return np.asarray([self.origin - half, self.origin + half])

    def contains(self, point: Sequence[float], tolerance: float = 1e-9) -> bool:
        """Test whether a point lies inside the room within a small tolerance."""

        point_array = np.asarray(point)
        low, high = self.bounds
        return bool(np.all(point_array >= low - tolerance) and np.all(point_array <= high + tolerance))


def get_paths(
    scene: SceneLike,
    source_pos: Sequence[float],
    array_pose: RigidPose,
    max_order: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return shoebox image positions and gains up to the requested reflection order.

    `array_pose` is part of the stable interface for a future ray-tracing path solver.
    It is intentionally not used by the shoebox solver, because room paths depend on
    the source and walls rather than the microphone location.
    """

    del array_pose
    if max_order < 0:
        raise ValueError("max_order must be non-negative")
    point = np.asarray(source_pos, dtype=float)
    bounds = np.asarray(scene.bounds, dtype=float)
    if np.any(point < bounds[0]) or np.any(point > bounds[1]):
        raise ValueError(f"Source {point.tolist()} lies outside room bounds")

    reflection_coefficient = np.sqrt(max(0.0, 1.0 - scene.wall_absorption))
    images: list[tuple[np.ndarray, float]] = [(point.copy(), 1.0)]
    frontier: list[tuple[np.ndarray, float, int | None]] = [(point.copy(), 1.0, None)]
    seen = {tuple(np.round(point, 12))}
    for _ in range(max_order):
        next_frontier: list[tuple[np.ndarray, float, int | None]] = []
        for virtual, gain, previous_wall in frontier:
            for wall in range(6):
                if wall == previous_wall:
                    continue
                axis = wall // 2
                plane = bounds[wall % 2, axis]
                reflected = virtual.copy()
                reflected[axis] += 2.0 * (plane - reflected[axis])
                image_key = tuple(np.round(reflected, 12))
                if image_key in seen:
                    continue
                seen.add(image_key)
                reflected_gain = gain * reflection_coefficient
                images.append((reflected, reflected_gain))
                next_frontier.append((reflected, reflected_gain, wall))
        frontier = next_frontier
    return (
        np.asarray([image for image, _ in images], dtype=float),
        np.asarray([gain for _, gain in images], dtype=float),
    )
