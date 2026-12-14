"""Rigid transformation between device and room frames."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Sequence
import numpy as np

@dataclass(frozen=True)
class RigidPose:
    """Pose mapping local points into world coordinates: p_w = R @ p_l + t."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def identity(cls, translation: Sequence[float] = (0.0, 0.0, 0.0)) -> "RigidPose":
        return cls(np.eye(3), np.asarray(translation, dtype=float))

    @property
    def forward(self) -> np.ndarray:
        """Return the world-space direction along the camera's local +Z axis."""

        return self.rotation @ np.asarray([0.0, 0.0, 1.0])

    def transform_points(self, local_points: np.ndarray) -> np.ndarray:
        """Map local geometry into world coordinates with the pose."""

        points = np.asarray(local_points, dtype=float)
        return points @ self.rotation.T + self.translation

    def to_local(self, world_points: np.ndarray) -> np.ndarray:
        """Transform world coordinates into the device frame."""
        return (np.asarray(world_points, dtype=float) - self.translation) @ self.rotation

    def moved(
        self, yaw: float = 0.0, pitch: float = 0.0, local_delta: Sequence[float] = (0, 0, 0)
    ) -> "RigidPose":
        """Apply local yaw, pitch, and translation to produce a new pose."""

        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        yaw_rotation = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        pitch_rotation = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
        rotation = self.rotation @ yaw_rotation @ pitch_rotation
        translation = self.translation + rotation @ np.asarray(local_delta, dtype=float)
        return RigidPose(rotation, translation)
