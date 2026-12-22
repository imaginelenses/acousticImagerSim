"""Device-frame pinhole camera model."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PinholeCamera:
    """Pinhole intrinsics shared by optical projection and acoustic focusing."""

    width_px: int = 640
    height_px: int = 480
    fov_x_deg: float = 78.0
    near_m: float = 0.02
    far_m: float = 30.0

    @property
    def aspect(self) -> float:
        """Return the image width-to-height ratio."""

        return self.width_px / self.height_px

    @property
    def fov_y_rad(self) -> float:
        """Derive vertical field of view from horizontal FOV and aspect ratio."""

        return 2.0 * np.arctan(np.tan(np.deg2rad(self.fov_x_deg) / 2.0) / self.aspect)

    @property
    def intrinsics(self) -> np.ndarray:
        """Return the 3 x 3 camera matrix in pixel units."""

        fov_x = np.deg2rad(self.fov_x_deg)
        fx = self.width_px / (2.0 * np.tan(fov_x / 2.0))
        fy = self.height_px / (2.0 * np.tan(self.fov_y_rad / 2.0))
        return np.asarray(
            [[fx, 0.0, self.width_px / 2.0], [0.0, fy, self.height_px / 2.0], [0.0, 0.0, 1.0]]
        )

    def project(self, points_local: np.ndarray) -> np.ndarray:
        """Project device-frame points into top-left-origin image coordinates."""

        points = np.atleast_2d(points_local)
        local = points
        z = local[:, 2]
        projected = local @ self.intrinsics.T
        result = np.full((points.shape[0], 2), np.nan)
        visible = z > self.near_m
        result[visible] = projected[visible, :2] / z[visible, None]
        result[:, 1] = self.height_px - result[:, 1]
        return result
