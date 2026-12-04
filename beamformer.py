"""Cached Welch CSM and spherical-wave delay-and-sum beamforming."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft

from acoustic_sim import RigidPose
from array_geometry import SPEED_OF_SOUND


@dataclass(frozen=True)
class PinholeCamera:
    width_px: int = 640
    height_px: int = 480
    fov_x_deg: float = 78.0
    near_m: float = 0.02
    far_m: float = 30.0

    @property
    def aspect(self) -> float:
        return self.width_px / self.height_px

    @property
    def fov_y_rad(self) -> float:
        return 2.0 * np.arctan(np.tan(np.deg2rad(self.fov_x_deg) / 2.0) / self.aspect)

    @property
    def intrinsics(self) -> np.ndarray:
        fov_x = np.deg2rad(self.fov_x_deg)
        fx = self.width_px / (2.0 * np.tan(fov_x / 2.0))
        fy = self.height_px / (2.0 * np.tan(self.fov_y_rad / 2.0))
        return np.asarray(
            [[fx, 0.0, self.width_px / 2.0], [0.0, fy, self.height_px / 2.0], [0.0, 0.0, 1.0]]
        )

    def project_world(self, points_world: np.ndarray, pose: RigidPose) -> np.ndarray:
        points = np.atleast_2d(points_world)
        local = (points - pose.translation) @ pose.rotation
        z = local[:, 2]
        projected = local @ self.intrinsics.T
        result = np.full((points.shape[0], 2), np.nan)
        visible = z > self.near_m
        result[visible] = projected[visible, :2] / z[visible, None]
        result[:, 1] = self.height_px - result[:, 1]
        return result


@dataclass(frozen=True)
class ScanGrid:
    points_world: np.ndarray
    rows: int
    cols: int
    focus_distance_m: float

    @classmethod
    def camera_plane(
        cls,
        camera: PinholeCamera,
        pose: RigidPose,
        focus_distance_m: float,
        rows: int = 48,
        cols: int = 64,
    ) -> "ScanGrid":
        if focus_distance_m <= 0.0:
            raise ValueError("focus_distance_m must be positive")
        half_width = focus_distance_m * np.tan(np.deg2rad(camera.fov_x_deg) / 2.0)
        half_height = focus_distance_m * np.tan(camera.fov_y_rad / 2.0)
        xs = np.linspace(-half_width, half_width, cols, endpoint=True)
        ys = np.linspace(half_height, -half_height, rows, endpoint=True)
        x_grid, y_grid = np.meshgrid(xs, ys)
        local = np.column_stack(
            (
                x_grid.ravel(),
                y_grid.ravel(),
                np.full(rows * cols, focus_distance_m),
            )
        )
        return cls(
            pose.transform_points(local),
            rows,
            cols,
            focus_distance_m,
        )

    def world_to_grid_indices(
        self, camera: PinholeCamera, pose: RigidPose, points_world: np.ndarray
    ) -> np.ndarray:
        pixels = camera.project_world(points_world, pose)
        columns = np.rint(pixels[:, 0] / camera.width_px * (self.cols - 1)).astype(int)
        rows = np.rint(
            pixels[:, 1] / camera.height_px * (self.rows - 1)
        ).astype(int)
        return np.column_stack((rows, columns))


def compute_csm(
    microphone_signals: np.ndarray,
    sample_rate: float,
    block_size: int = 512,
    overlap: float = 0.5,
    diagonal_removal: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute a Welch-averaged 64 x 64 narrowband CSM for every FFT bin."""

    signals = np.asarray(microphone_signals, dtype=float)
    if signals.ndim != 2:
        raise ValueError("microphone_signals must be a channels x samples array")
    if not 64 <= block_size <= 8192 or block_size > signals.shape[1]:
        raise ValueError("block_size must be between 64, 8192 and the signal length")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    hop = max(1, int(block_size * (1.0 - overlap)))
    starts = np.arange(0, signals.shape[1] - block_size + 1, hop)
    if starts.size == 0:
        raise ValueError("Signal is too short for one Welch block")
    window = np.hanning(block_size)
    blocks = np.stack([signals[:, start : start + block_size] for start in starts], axis=1)
    spectra = fft.rfft(blocks * window[None, None, :], axis=2)
    spectra /= np.linalg.norm(window) + np.finfo(float).tiny
    csm = np.einsum("mbf,nbf->mnf", spectra, spectra.conj(), optimize=True)
    csm /= starts.size
    if diagonal_removal:
        diagonal = np.arange(signals.shape[0])
        csm[diagonal, diagonal, :] = 0.0
    frequencies = fft.rfftfreq(block_size, d=1.0 / sample_rate)
    return csm, frequencies, starts.size


class BeamformerEngine:
    """Blind DAS beamformer. It has no source-position input."""

    def __init__(
        self,
        microphone_signals: np.ndarray,
        microphone_coords_local_m: np.ndarray,
        array_pose: RigidPose,
        sample_rate: float,
        grid: ScanGrid,
        block_size: int = 512,
        overlap: float = 0.5,
        diagonal_removal: bool = True,
    ) -> None:
        self.microphone_coords_world_m = array_pose.transform_points(
            np.asarray(microphone_coords_local_m, dtype=float)
        )
        self.csm, self.frequencies_hz, self.block_count = compute_csm(
            microphone_signals,
            sample_rate,
            block_size=block_size,
            overlap=overlap,
            diagonal_removal=diagonal_removal,
        )
        self.grid = grid
        self.distances_m = np.linalg.norm(
            grid.points_world[:, None, :]
            - self.microphone_coords_world_m[None, :, :],
            axis=2,
        )
        self._map_cache: dict[int, np.ndarray] = {}

    def frequency_bin_indices(self, low_hz: float, high_hz: float) -> np.ndarray:
        if low_hz >= high_hz:
            raise ValueError("low_hz must be less than high_hz")
        return np.flatnonzero(
            (self.frequencies_hz >= low_hz) & (self.frequencies_hz <= high_hz)
        )

    def bin_power_map(self, bin_index: int) -> np.ndarray:
        if bin_index in self._map_cache:
            return self._map_cache[bin_index]
        if not 0 <= bin_index < self.frequencies_hz.size:
            raise IndexError("frequency bin index is out of range")
        wave_number = 2.0 * np.pi * self.frequencies_hz[bin_index] / SPEED_OF_SOUND
        steering = np.exp(-1j * wave_number * self.distances_m) / np.maximum(
            self.distances_m, 1e-9
        )
        steering /= np.linalg.norm(steering, axis=1)[:, None] + np.finfo(float).tiny
        covariance = self.csm[:, :, bin_index]
        power = np.einsum(
            "pi,ij,pj->p",
            steering.conj(),
            covariance,
            steering,
            optimize=True,
        )
        output = np.real(power).reshape(self.grid.rows, self.grid.cols)
        output -= output.min()
        output /= output.max() + np.finfo(float).tiny
        self._map_cache[bin_index] = output
        return output

    def power_map(self, low_hz: float, high_hz: float) -> np.ndarray:
        bins = self.frequency_bin_indices(low_hz, high_hz)
        if bins.size == 0:
            raise ValueError("Passband contains no FFT bins")
        maps = np.stack([self.bin_power_map(int(index)) for index in bins])
        # Cross-spectral energy prevents empty/noisy bins from dominating while
        # preserving incoherent accumulation within the selected passband.
        weights = np.asarray(
            [np.linalg.norm(self.csm[:, :, index]) for index in bins], dtype=float
        )
        weights = np.maximum(weights, 0.0)
        if weights.max() <= 0.0:
            weights.fill(1.0)
        weights /= weights.max()
        output = np.average(maps, axis=0, weights=weights)
        return np.maximum(output, 0.0)

    def power_map_db(
        self, low_hz: float, high_hz: float, reference: float | None = None
    ) -> np.ndarray:
        power = self.power_map(low_hz, high_hz)
        peak = float(power.max())
        if peak <= 0.0:
            return np.full_like(power, -np.inf)
        divisor = peak if reference is None else max(reference, np.finfo(float).tiny)
        return 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny) / divisor)

    @property
    def cached_map_count(self) -> int:
        return len(self._map_cache)


def apply_dynamic_range(
    map_db: np.ndarray,
    dynamic_range_db: float,
    ceiling_db: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized colour values and alpha for a peak-relative dB map."""

    if dynamic_range_db <= 0.0:
        raise ValueError("dynamic_range_db must be positive")
    clipped = np.clip(map_db, ceiling_db - dynamic_range_db, ceiling_db)
    normalized = (clipped - (ceiling_db - dynamic_range_db)) / dynamic_range_db
    alpha = np.clip((map_db - (ceiling_db - dynamic_range_db)) / max(dynamic_range_db, 1e-9), 0.0, 1.0)
    return normalized, alpha


if __name__ == "__main__":
    from acoustic_sim import RigidPose, ShoeboxRoom, SoundSource, synthesize_microphone_signals
    from array_geometry import build_spiral_geometry

    sample_rate = 96_000.0
    room = ShoeboxRoom()
    array = build_spiral_geometry()
    pose = RigidPose.identity((0.0, 0.0, -1.25))
    samples = int(0.03 * sample_rate)
    t = np.arange(samples) / sample_rate
    source = SoundSource(np.asarray([0.0, 0.0, 0.8]), np.sin(2 * np.pi * 30_000 * t))
    channels = synthesize_microphone_signals(
        [source], array.active_coords_m, pose, room, sample_rate
    )
    camera = PinholeCamera()
    grid = ScanGrid.camera_plane(camera, pose, 2.0)
    engine = BeamformerEngine(channels, array.active_coords_m, pose, sample_rate, grid)
    heatmap = engine.power_map(29_000.0, 31_000.0)
    print(f"peak grid pixel: {np.unravel_index(np.argmax(heatmap), heatmap.shape)}")
