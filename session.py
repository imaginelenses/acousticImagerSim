"""Composition of simulation, blind imaging, and optical rendering.

Only this layer connects world observations to the imager. Pose, source
positions, and reflection metadata are reserved for simulation and rendering;
the imager receives only microphone signals and device geometry.
"""
from __future__ import annotations

import numpy as np

from imager import AcousticImager, MicArray, PinholeCamera, build_spiral_array
from rendering.faceplate import render_faceplate_image
from imager.beamformer import REFERENCE_PRESSURE_PA
from rendering.heatmap import DEFAULT_PALETTE, PALETTES, apply_dynamic_range, blend_heatmap, draw_db_colorbar, palette_rgb, resize_power_map
from rendering.peaks import AcousticPeak, detect_peaks, draw_peaks
from rendering.scene import SceneRenderer
from simulation import AcousticEnv, RigidPose, ShoeboxRoom, default_sources
from simulation.env import Info, Observation


class ImagingSession:
    """Own state transitions and reuse the least expensive valid result."""

    def __init__(self, env: AcousticEnv, imager: AcousticImager, renderer: SceneRenderer,
                 array: MicArray, seed: int = 0) -> None:
        self.env = env
        self.imager = imager
        self.renderer = renderer
        self.array = array
        self.observation, self.info = env.reset(seed)
        self.imager.process(self.observation["mic_signals"])
        self._last_band: tuple[float, float] | None = None
        self._last_map: np.ndarray | None = None
        self._last_optical_rgb: np.ndarray | None = None
        self._last_image_power: np.ndarray | None = None
        self._last_image_db: np.ndarray | None = None
        self._band_frequency_hz = 0.0
        self.detected_peaks: list[AcousticPeak] = []

    @classmethod
    def create_default(cls, seed: int = 0) -> "ImagingSession":
        room = ShoeboxRoom()
        array = build_spiral_array()
        camera = PinholeCamera()
        pose = RigidPose.identity((0.0, -0.95, -room.depth / 2 + 0.15))
        env = AcousticEnv(room, default_sources(seed=seed), array.active_coords_m, initial_pose=pose)
        imager = AcousticImager(array.active_coords_m, env.sample_rate, camera,
                                 speed_of_sound=env.speed_of_sound)
        return cls(env, imager, SceneRenderer(room, camera), array, seed)

    def _accept(self, observation: Observation, info: Info) -> None:
        self.observation, self.info = observation, info
        self.imager.process(observation["mic_signals"])
        self._last_band = None
        self._last_map = None
        self._last_optical_rgb = None
        self._last_image_power = None
        self._last_image_db = None
        self.detected_peaks = []

    def step(self) -> None:
        """Advance to the next mathematical source block at the current pose."""
        self._accept(*self.env.step(None))

    def move_camera(self, yaw: float = 0.0, pitch: float = 0.0,
                    local_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self._accept(*self.env.step({"yaw": yaw, "pitch": pitch, "local_delta": local_delta}))

    def reset_camera(self) -> None:
        self._accept(*self.env.step({"reset_pose": True}))

    def set_reflection_order(self, value: int) -> None:
        if value != self.env.reflection_order:
            self.env.set_reflection_order(value)
            self.step()

    def set_focus(self, focus_distance_m: float) -> None:
        """Rebuild scan-plane steering geometry while reusing the current CSM."""
        if not 0.25 <= focus_distance_m <= 10:
            raise ValueError("focus distance must be between 0.25 and 10 metres")
        if abs(focus_distance_m - self.focus_distance_m) > 1e-9:
            self.imager.set_focus(focus_distance_m)
            self._last_band = None
            self._last_map = None
            self._last_image_power = None
            self._last_image_db = None
            self.detected_peaks = []

    def render(self, low_hz: float, high_hz: float, min_db_spl: float,
               max_db_spl: float, show_sources: bool, *, colorbar: bool = True,
               palette: str = DEFAULT_PALETTE) -> np.ndarray:
        band = (float(low_hz), float(high_hz))
        if not np.isfinite(min_db_spl) or not np.isfinite(max_db_spl) or max_db_spl - min_db_spl < 3:
            raise ValueError("Max dB SPL must be at least 3 dB above Min")
        if self._last_map is None or self._last_band != band:
            self._last_map = self.imager.signed_power_map(*band)
            self._last_band = band
            self._last_image_power = None
            self._last_image_db = None
            indices = self.imager.frequency_bin_indices(*band)
            frequencies = self.imager.frequencies_hz
            if frequencies is None:
                raise RuntimeError("frequency bins unavailable after beamforming")
            positive_indices = indices[frequencies[indices] > 0]
            weights = np.array([
                np.maximum(self.imager.bin_power_map(int(index)), 0).sum()
                for index in positive_indices
            ])
            denominator = np.sum(weights / frequencies[positive_indices])
            self._band_frequency_hz = (
                float(weights.sum() / denominator) if denominator > 0
                else self.imager.sample_rate / self.imager.block_size
            )
        if self._last_optical_rgb is None:
            self._last_optical_rgb = self.renderer.render_rgb(
                self.info["pose"], self.info["sources"], False
            )
        rgb = self._last_optical_rgb
        if self._last_image_power is None or self._last_image_db is None:
            self._last_image_power = resize_power_map(self._last_map, rgb.shape[1], rgb.shape[0])
            with np.errstate(divide="ignore"):
                self._last_image_db = 10.0 * np.log10(
                    self._last_image_power / REFERENCE_PRESSURE_PA**2
                )
        image_power = self._last_image_power
        image_map = self._last_image_db
        normalized, alpha = apply_dynamic_range(image_map, min_db_spl, max_db_spl)
        frame = blend_heatmap(rgb, normalized, alpha, palette)
        if show_sources:
            frame = self.renderer.draw_sources(frame, self.info["pose"], self.info["sources"])
        # A power-weighted frequency better represents wide bands than their midpoint.
        cell_width = 2 * np.tan(np.deg2rad(self.imager.camera.fov_x_deg) / 2) / (self.imager.grid.cols - 1)
        separation = max(1.0, 0.886 * self.imager.speed_of_sound
                         / (self._band_frequency_hz * self.array.max_active_aperture_m * cell_width))
        separation_px = separation * rgb.shape[1] / self._last_map.shape[1]
        self.detected_peaks = detect_peaks(image_power, min_db_spl, separation_px)
        frame = draw_peaks(frame, self.detected_peaks, image_power.shape)
        return draw_db_colorbar(frame, min_db_spl, max_db_spl, palette) if colorbar else frame

    def spectrum_db(self) -> tuple[np.ndarray, np.ndarray]:
        """Raw mic-averaged dB SPL spectrum of the current block, for the plot."""
        return self.imager.spectrum_db()

    def faceplate_image(self, size: int = 700) -> np.ndarray:
        return render_faceplate_image(self.array, size)

    @property
    def aperture_mm(self) -> float:
        return self.array.max_active_aperture_m * 1000.0

    @property
    def focus_distance_m(self) -> float:
        return self.imager.grid.focus_distance_m

    @property
    def cached_map_count(self) -> int:
        return self.imager.cached_map_count

