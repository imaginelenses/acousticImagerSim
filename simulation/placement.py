"""Shared asset-to-room transform and named compressor anchor coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

CM_TO_METERS = 0.01

# Axis permutation mapping FBX Y-up centimeter axes (x_fb, y_up, z_lr)
# to room axes (x_lr, y_up, z_fb) so the front (gauges, FORTE logo, 2.0HP) faces -Z.
_AXIS_MATRIX = np.asarray(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=float,
)

# Canonical bounds of Compressor.fbx after PreRotation and Lcl Translation (in cm).
# Used so simulation sources and rendered mesh share the exact same placement matrix.
_CANONICAL_TANK_Z_CM = (-64.3376, 44.4700)
_CANONICAL_Y_MIN_CM = 0.3372
_CANONICAL_X_DEPTH_CM = (-27.7577, 28.5620)

# Named anchor points in the asset's local Y-up centimeter frame.
COMPRESSOR_ANCHORS_CM: dict[str, np.ndarray] = {
    # Threaded coupling where the hose meets the regulator/gauge manifold (far right)
    "hose_coupling": np.asarray([0.5, 59.0, 53.0], dtype=float),
    # Left end cap of the white/silver motor housing near the shaft/fan side (far left)
    "motor_end_cap": np.asarray([-0.6, 59.5, -56.5], dtype=float),
}


@dataclass(frozen=True)
class CompressorPlacement:
    """Rigid + scale transform placing the compressor asset in room meters."""

    scale: float
    axis_matrix: np.ndarray
    translation_m: np.ndarray

    @classmethod
    def from_model_bounds(
        cls,
        body_z_bounds_cm: tuple[float, float] = _CANONICAL_TANK_Z_CM,
        y_min_cm: float = _CANONICAL_Y_MIN_CM,
        depth_x_bounds_cm: tuple[float, float] = _CANONICAL_X_DEPTH_CM,
        bottom_center_m: Sequence[float] = (0.0, -2.0, 0.90),
        scale: float = CM_TO_METERS,
    ) -> "CompressorPlacement":
        """Build placement mapping model cm to room meters seated at bottom_center_m."""
        body_center_x_m = 0.5 * (body_z_bounds_cm[0] + body_z_bounds_cm[1]) * scale
        y_floor_m = y_min_cm * scale
        depth_center_z_m = 0.5 * (depth_x_bounds_cm[0] + depth_x_bounds_cm[1]) * scale
        target = np.asarray(bottom_center_m, dtype=float)
        translation = np.asarray(
            [
                target[0] - body_center_x_m,
                target[1] - y_floor_m,
                target[2] - depth_center_z_m,
            ],
            dtype=float,
        )
        return cls(scale=float(scale), axis_matrix=_AXIS_MATRIX.copy(), translation_m=translation)

    @property
    def matrix_4x4(self) -> np.ndarray:
        """Return the 4x4 homogeneous transform from model units to room meters."""
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = self.scale * self.axis_matrix
        mat[:3, 3] = self.translation_m
        return mat

    def transform_points(self, points_cm: np.ndarray) -> np.ndarray:
        """Transform asset-local centimeter coordinates into room meters."""
        pts = np.asarray(points_cm, dtype=float)
        return self.scale * (pts @ self.axis_matrix.T) + self.translation_m

    def transform_directions(self, vectors: np.ndarray) -> np.ndarray:
        """Rotate asset-local normal/direction vectors into room space."""
        vecs = np.asarray(vectors, dtype=float)
        return vecs @ self.axis_matrix.T


def default_compressor_placement(
    bottom_center_m: Sequence[float] = (0.0, -2.0, 0.90),
) -> CompressorPlacement:
    """Return the canonical placement of the compressor on the room floor."""
    return CompressorPlacement.from_model_bounds(bottom_center_m=bottom_center_m)


def compressor_anchor_room_m(
    anchor_name: str,
    local_offset_cm: Sequence[float] = (0.0, 0.0, 0.0),
    placement: CompressorPlacement | None = None,
) -> np.ndarray:
    """Compute a room-space position from a named asset anchor and local cm offset."""
    if anchor_name not in COMPRESSOR_ANCHORS_CM:
        raise KeyError(f"Unknown compressor anchor {anchor_name!r}; expected one of {sorted(COMPRESSOR_ANCHORS_CM)}")
    active_placement = placement or default_compressor_placement()
    point_cm = COMPRESSOR_ANCHORS_CM[anchor_name] + np.asarray(local_offset_cm, dtype=float)
    return active_placement.transform_points(point_cm)
