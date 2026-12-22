"""Blind, device-frame spherical delay-and-sum acoustic imager."""
from __future__ import annotations

import numpy as np

from .camera import PinholeCamera
from .csm import compute_autospectrum, compute_csm, window_power_correction
from .grid import ScanGrid

REFERENCE_PRESSURE_PA = 20e-6


class AcousticImager:
    """Analyze microphone samples without knowledge of the surrounding world.

    Microphones and scan points are in the same fixed device frame. Processing
    new samples invalidates the per-frequency maps; changing focus retains the
    cross-spectral matrices but invalidates maps on the old scan plane.
    """

    def __init__(
        self,
        microphone_coords_local_m: np.ndarray,
        sample_rate: float,
        camera: PinholeCamera | None = None,
        speed_of_sound: float = 343.0,
        grid_shape: tuple[int, int] = (48, 64),
        block_size: int = 512,
        overlap: float = 0.5,
        diagonal_removal: bool = True,
    ) -> None:
        coords = np.asarray(microphone_coords_local_m, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords):
            raise ValueError("microphone coordinates must have shape (channels, 3)")
        if diagonal_removal and len(coords) < 2:
            raise ValueError("diagonal removal requires at least two microphones")
        if sample_rate <= 0 or speed_of_sound <= 0:
            raise ValueError("sample rate and speed of sound must be positive")
        if len(grid_shape) != 2 or min(grid_shape) < 2:
            raise ValueError("grid shape must contain at least two rows and columns")
        self.microphone_coords_local_m = coords.copy()
        self.sample_rate = sample_rate
        self.camera = camera or PinholeCamera()
        self.speed_of_sound = speed_of_sound
        self.grid_shape = grid_shape
        self.block_size = block_size
        self.overlap = overlap
        self.diagonal_removal = diagonal_removal
        self.csm: np.ndarray | None = None
        self.frequencies_hz: np.ndarray | None = None
        self.block_count = 0
        self._autospectrum: np.ndarray | None = None
        self._map_cache: dict[int, np.ndarray] = {}
        self.set_focus(2.3)

    def set_focus(self, focus_distance_m: float) -> None:
        """Replace the scan plane while retaining the current CSM."""
        self.grid = ScanGrid.camera_plane(
            self.camera, focus_distance_m, rows=self.grid_shape[0], cols=self.grid_shape[1]
        )
        self.distances_m = np.linalg.norm(
            self.grid.points_local[:, None, :] - self.microphone_coords_local_m[None, :, :],
            axis=2,
        )
        # Precompute frequency-independent spherical 1/r normalization weights
        inv_r = 1.0 / np.maximum(self.distances_m, 1e-9)
        self._norm_weights = inv_r / (np.linalg.norm(inv_r, axis=1, keepdims=True) + np.finfo(float).tiny)
        channel_count = len(self.microphone_coords_local_m)
        if self.diagonal_removal and channel_count > 1:
            squared_weights = self._norm_weights**2
            # Retain the off-diagonal gain for this pixel's spherical amplitudes.
            cross_gain = 2 * np.sum(
                squared_weights[:, 1:] * np.cumsum(squared_weights[:, :-1], axis=1), axis=1
            )
            self._array_gain = channel_count * cross_gain
        else:
            self._array_gain = channel_count
        self._map_cache.clear()

    def process(self, microphone_signals: np.ndarray) -> None:
        """Compute new cross-spectral matrices and discard prior spatial maps."""
        signals = np.asarray(microphone_signals)
        if signals.ndim != 2 or signals.shape[0] != len(self.microphone_coords_local_m):
            raise ValueError("microphone signal channels must match the array")
        self.csm, self.frequencies_hz, self.block_count = compute_csm(
            signals, self.sample_rate, self.block_size, self.overlap, self.diagonal_removal
        )
        self._map_cache.clear()
        self._autospectrum = compute_autospectrum(signals, self.block_size, self.overlap)

    def pixel_to_grid_index(self, pixels: np.ndarray) -> np.ndarray:
        """Map camera pixels to row/column indices on the scan grid."""
        pixels = np.atleast_2d(pixels)
        if not np.all(np.isfinite(pixels)):
            raise ValueError("camera pixels must be finite")
        # Cell i is centred at (i + 0.5) cell widths from the image edge.
        columns = np.rint(pixels[:, 0] / self.camera.width_px * self.grid.cols - 0.5).astype(int)
        rows = np.rint(pixels[:, 1] / self.camera.height_px * self.grid.rows - 0.5).astype(int)
        columns = np.clip(columns, 0, self.grid.cols - 1)
        rows = np.clip(rows, 0, self.grid.rows - 1)
        return np.column_stack((rows, columns))

    def frequency_bin_indices(self, low_hz: float, high_hz: float) -> np.ndarray:
        if self.frequencies_hz is None:
            raise RuntimeError("process microphone signals before requesting a map")
        if low_hz >= high_hz:
            raise ValueError("low_hz must be less than high_hz")
        return np.flatnonzero(
            (self.frequencies_hz >= low_hz) & (self.frequencies_hz <= high_hz)
        )

    def bin_power_map(self, bin_index: int) -> np.ndarray:
        """Return the signed mean-square pressure contribution of one FFT bin.

        ``compute_csm`` uses coherent-gain normalization, so applying the
        rFFT one-sided factor converts the CSM amplitude cross-products into
        line power. The window-power correction then makes that bin contribute
        the correct integrated mean-square pressure when leakage bins are
        summed. With diagonal removal, the gain correction accounts for the
        spherical steering amplitudes at each scan point.
        """
        if self.csm is None or self.frequencies_hz is None:
            raise RuntimeError("process microphone signals before requesting a map")
        if bin_index in self._map_cache:
            return self._map_cache[bin_index]
        if not 0 <= bin_index < len(self.frequencies_hz):
            raise IndexError("frequency bin index is out of range")
        wave_number = 2.0 * np.pi * self.frequencies_hz[bin_index] / self.speed_of_sound
        steering = np.exp(-1j * wave_number * self.distances_m) * self._norm_weights
        # Re(a^H C a) = Re(sum_m (a^H C)_m a_m); conj(a) = (Re(a), -Im(a)), so Re((a^H C)_m a_m) = pr*ar - pi*ai
        csm_bin = self.csm[:, :, bin_index]
        steering_conj = steering.conj()
        projected = steering_conj @ csm_bin
        power = np.sum(projected.real * steering.real - projected.imag * steering.imag, axis=1)
        is_nyquist = self.block_size % 2 == 0 and bin_index == len(self.frequencies_hz) - 1
        one_sided_factor = 1.0 if bin_index == 0 or is_nyquist else 2.0
        integrated_bin_scale = one_sided_factor * window_power_correction(self.block_size)
        output = (power * (integrated_bin_scale / self._array_gain)).reshape(
            self.grid.rows, self.grid.cols
        )
        self._map_cache[bin_index] = output
        return output

    def signed_power_map(self, low_hz: float, high_hz: float) -> np.ndarray:
        """Sum bin estimates, retaining negative values from diagonal removal."""
        bins = self.frequency_bin_indices(low_hz, high_hz)
        if not bins.size:
            raise ValueError("Passband contains no FFT bins")
        maps = (self.bin_power_map(int(index)) for index in bins)
        return np.add.reduce(list(maps))

    def power_map(self, low_hz: float, high_hz: float) -> np.ndarray:
        """Return nonnegative mean-square pressure for the selected FFT bins."""
        return np.maximum(self.signed_power_map(low_hz, high_hz), 0.0)

    def power_map_db(self, low_hz: float, high_hz: float) -> np.ndarray:
        """Return in-band dB SPL, assuming microphone samples are in pascals."""
        power = self.power_map(low_hz, high_hz)
        with np.errstate(divide="ignore"):
            return 10.0 * np.log10(power / REFERENCE_PRESSURE_PA**2)

    def spectrum_db(self) -> tuple[np.ndarray, np.ndarray]:
        """Return FFT frequencies and the raw mic-averaged power spectrum in dB SPL per bin.

        This is not beamformed or gated by the passband and display range.
        Changes in microphone signals, including those caused by moving a
        directional array, can change the spectrum.
        """
        if self.frequencies_hz is None or self._autospectrum is None:
            raise RuntimeError("process() must be called before spectrum_db()")
        with np.errstate(divide="ignore"):
            return self.frequencies_hz, 10.0 * np.log10(self._autospectrum / REFERENCE_PRESSURE_PA**2)

    @property
    def cached_map_count(self) -> int:
        return len(self._map_cache)
