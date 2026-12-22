"""Camera-aligned scan plane in device coordinates."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .camera import PinholeCamera

@dataclass(frozen=True)
class ScanGrid:
    """Regular camera-plane sampling points in device coordinates."""

    points_local: np.ndarray
    rows: int
    cols: int
    focus_distance_m: float

    @classmethod
    def camera_plane(
        cls,
        camera: PinholeCamera,
        focus_distance_m: float,
        rows: int = 48,
        cols: int = 64,
    ) -> "ScanGrid":
        """Construct a focus plane covering the camera field of view."""

        if focus_distance_m <= 0.0:
            raise ValueError("focus_distance_m must be positive")
        half_width = focus_distance_m * np.tan(np.deg2rad(camera.fov_x_deg) / 2.0)
        half_height = focus_distance_m * np.tan(camera.fov_y_rad / 2.0)
        # Sample at the centres of equal image cells, not from edge to edge: the
        # bilinear resize that draws the map treats each value as a cell centre.
        xs = half_width * ((2.0 * np.arange(cols) + 1.0) / cols - 1.0)
        ys = half_height * (1.0 - (2.0 * np.arange(rows) + 1.0) / rows)
        x_grid, y_grid = np.meshgrid(xs, ys)
        local = np.column_stack(
            (
                x_grid.ravel(),
                y_grid.ravel(),
                np.full(rows * cols, focus_distance_m),
            )
        )
        return cls(
            local,
            rows,
            cols,
            focus_distance_m,
        )
