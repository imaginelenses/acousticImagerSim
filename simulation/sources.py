"""Repeatable mathematical sources defined at every absolute sample time.

Each source is a sum of sinusoids (pulsed sources add a burst envelope), so it
can be evaluated at any sample index without looped audio buffers. Propagation
samples it with history and margin around a block and applies delays by FFT.
Seeded phases and frequencies give repeatable noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .placement import compressor_anchor_room_m


def _splitmix64_pair(indices: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return stateless deterministic uniform [0, 1) pairs keyed by (seed, index)."""
    with np.errstate(over="ignore"):
        seed_mix = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0xBF58476D1CE4E5B9)
        x = np.asarray(indices, dtype=np.int64).view(np.uint64) + seed_mix
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        u1 = x ^ (x >> np.uint64(31))
        y = x + np.uint64(0x9E3779B97F4A7C15)
        y = (y ^ (y >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        y = (y ^ (y >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        u2 = y ^ (y >> np.uint64(31))
    scale = 1.0 / float(1 << 53)
    return (u1 >> np.uint64(11)) * scale, (u2 >> np.uint64(11)) * scale


@dataclass(frozen=True)
class Source:
    position: np.ndarray
    sample_rate: float
    frequencies_hz: np.ndarray
    amplitudes: np.ndarray
    label: str = "source"

    def __post_init__(self) -> None:
        position = np.asarray(self.position, dtype=float)
        frequencies = np.asarray(self.frequencies_hz, dtype=float)
        amplitudes = np.asarray(self.amplitudes, dtype=complex)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("source position must contain three finite coordinates")
        if self.sample_rate <= 0 or not np.isfinite(self.sample_rate):
            raise ValueError("sample_rate must be finite and positive")
        if frequencies.ndim != 1 or not frequencies.size or amplitudes.shape != frequencies.shape:
            raise ValueError("source frequencies and amplitudes must be equal nonempty vectors")
        if (not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(amplitudes))
                or np.any(frequencies <= 0) or np.any(frequencies >= self.sample_rate / 2)):
            raise ValueError("source frequencies must be finite and strictly inside Nyquist")
        object.__setattr__(self, "position", position.copy())
        object.__setattr__(self, "frequencies_hz", frequencies.copy())
        object.__setattr__(self, "amplitudes", amplitudes.copy())
        object.__setattr__(self, "_base_waves_cache", None)

    def _get_base_waves(self, chunk: int) -> np.ndarray:
        """Cache the 1024-sample complex phasor tile for repeated read() calls."""
        cached = self._base_waves_cache
        if cached is not None and cached.shape[1] >= chunk:
            return cached[:, :chunk]
        size = max(chunk, 1024)
        base_dt = np.arange(size, dtype=np.float64) / self.sample_rate
        waves = np.exp(2j * np.pi * self.frequencies_hz[:, None] * base_dt)
        object.__setattr__(self, "_base_waves_cache", waves)
        return waves[:, :chunk]

    def read(self, start_sample: int, n: int) -> np.ndarray:
        """Evaluate the dry signal at absolute integer sample indices."""
        if n < 0:
            raise ValueError("sample count must be non-negative")
        if n == 0:
            return np.empty(0, dtype=float)
        chunk = 1024
        base_waves = self._get_base_waves(min(chunk, n))
        # Stack all chunk-start phase vectors into one (n_chunks, F) BLAS matrix multiply
        starts = np.arange(0, n, chunk, dtype=np.int64)
        t0s = (start_sample + starts) / self.sample_rate
        start_phasors = self.amplitudes[None, :] * np.exp(2j * np.pi * t0s[:, None] * self.frequencies_hz[None, :])
        if n % chunk == 0:
            return np.real(start_phasors @ base_waves).ravel()
        full_blocks = n // chunk
        result = np.empty(n, dtype=float)
        if full_blocks:
            result[:full_blocks * chunk] = np.real(start_phasors[:full_blocks] @ base_waves).ravel()
        rem = n - full_blocks * chunk
        result[full_blocks * chunk:] = np.real(start_phasors[-1] @ base_waves[:, :rem])
        return result


class ToneSource(Source):
    def __init__(
        self, position: Sequence[float], sample_rate: float, tone_hz: float,
        amplitude: float = 1.0, label: str = "tone",
    ) -> None:
        super().__init__(np.asarray(position), sample_rate, np.asarray([tone_hz]),
                         np.asarray([-1j * np.sqrt(2.0) * amplitude]), label)


class NoiseSource(Source):
    def __init__(
        self, position: Sequence[float], sample_rate: float, low_hz: float,
        high_hz: float, amplitude: float = 1.0, seed: int = 0,
        components: int = 1024, label: str = "noise",
    ) -> None:
        if components < 1 or not 0 < low_hz < high_hz < sample_rate / 2:
            raise ValueError("noise band and component count are invalid")
        rng = np.random.default_rng(seed)
        frequencies = rng.uniform(low_hz, high_hz, components)
        phases = rng.uniform(0.0, 2.0 * np.pi, components)
        amplitudes = amplitude * np.sqrt(2.0 / components) * np.exp(1j * phases)
        super().__init__(np.asarray(position), sample_rate, frequencies, amplitudes, label)


class ToneNoiseSource(Source):
    def __init__(
        self, position: Sequence[float], sample_rate: float, tone_hz: float,
        noise_low_hz: float, noise_high_hz: float, amplitude: float = 1.0,
        noise_ratio: float = 0.12, seed: int = 0, components: int = 1024,
        label: str = "tone and noise",
    ) -> None:
        noise = NoiseSource(position, sample_rate, noise_low_hz, noise_high_hz,
                            seed=seed, components=components)
        scale = amplitude / np.sqrt(1.0 + noise_ratio**2)
        frequencies = np.concatenate(([tone_hz], noise.frequencies_hz))
        amplitudes = scale * np.concatenate(([-1j * np.sqrt(2.0)], noise_ratio * noise.amplitudes))
        super().__init__(np.asarray(position), sample_rate, frequencies, amplitudes, label)


class PulsedNoiseSource(Source):
    """Repetitive exponentially decaying band-limited bursts on a stateless seeded schedule."""

    def __init__(
        self,
        position: Sequence[float],
        sample_rate: float,
        low_hz: float,
        high_hz: float,
        amplitude: float = 1.0,
        pulse_rate_hz: float = 143.0,
        burst_duration_s: float = 0.002,
        decay_s: float = 0.00055,
        amplitude_jitter_db: float = 3.0,
        timing_jitter_frac: float = 0.05,
        modulation_hz: float | None = 47.5,
        modulation_depth: float = 0.25,
        seed: int = 0,
        components: int = 1024,
        label: str = "pulsed noise",
    ) -> None:
        if components < 1 or not 0 < low_hz < high_hz < sample_rate / 2:
            raise ValueError("noise band and component count are invalid")
        if pulse_rate_hz <= 0 or burst_duration_s <= 0 or decay_s <= 0:
            raise ValueError("pulse rate, burst duration, and decay must be positive")
        if amplitude_jitter_db < 0 or not 0 <= timing_jitter_frac < 0.5:
            raise ValueError("jitter parameters are out of range")
        if modulation_hz is not None and modulation_hz < 0:
            raise ValueError("modulation frequency must be non-negative")
        if not 0.0 <= modulation_depth <= 1.0:
            raise ValueError("modulation depth must be between 0 and 1")

        rng = np.random.default_rng(seed)
        frequencies = rng.uniform(low_hz, high_hz, components)
        phases = rng.uniform(0.0, 2.0 * np.pi, components)
        amplitudes = amplitude * np.sqrt(2.0 / components) * np.exp(1j * phases)
        super().__init__(np.asarray(position), sample_rate, frequencies, amplitudes, label)
        object.__setattr__(self, "pulse_rate_hz", float(pulse_rate_hz))
        object.__setattr__(self, "burst_duration_s", float(burst_duration_s))
        object.__setattr__(self, "decay_s", float(decay_s))
        object.__setattr__(self, "amplitude_jitter_db", float(amplitude_jitter_db))
        object.__setattr__(self, "timing_jitter_frac", float(timing_jitter_frac))
        object.__setattr__(self, "modulation_hz", None if modulation_hz is None else float(modulation_hz))
        object.__setattr__(self, "modulation_depth", float(modulation_depth))
        object.__setattr__(self, "pulse_seed", int(seed) + 104_729)

    def envelope(self, times_s: np.ndarray) -> np.ndarray:
        """Evaluate the continuous-time burst envelope at arbitrary sample times."""
        times = np.asarray(times_s, dtype=np.float64)
        env = np.zeros_like(times, dtype=np.float64)
        if not times.size:
            return env
        period = 1.0 / self.pulse_rate_hz
        t_min = float(np.min(times))
        t_max = float(np.max(times))
        k_min = int(np.floor((t_min - self.burst_duration_s) / period)) - 1
        k_max = int(np.ceil(t_max / period)) + 1
        k_indices = np.arange(k_min, k_max + 1, dtype=np.int64)
        u_time, u_amp = _splitmix64_pair(k_indices, self.pulse_seed)
        burst_times = k_indices * period + (2.0 * u_time - 1.0) * self.timing_jitter_frac * period
        burst_gains = 10.0 ** (((2.0 * u_amp - 1.0) * self.amplitude_jitter_db) / 20.0)

        ramp_s = min(0.00015, 0.15 * self.burst_duration_s)
        for burst_t, burst_gain in zip(burst_times, burst_gains):
            dt = times - burst_t
            active = (dt >= 0.0) & (dt < self.burst_duration_s)
            if not np.any(active):
                continue
            dt_a = dt[active]
            shape = np.exp(-dt_a / self.decay_s)
            if ramp_s > 0.0:
                attack = dt_a < ramp_s
                if np.any(attack):
                    shape[attack] *= 0.5 * (1.0 - np.cos(np.pi * dt_a[attack] / ramp_s))
                release = dt_a > (self.burst_duration_s - ramp_s)
                if np.any(release):
                    shape[release] *= 0.5 * (
                        1.0 - np.cos(np.pi * (self.burst_duration_s - dt_a[release]) / ramp_s)
                    )
            env[active] += burst_gain * shape

        if self.modulation_hz is not None and self.modulation_depth > 0.0:
            env *= 1.0 - 0.5 * self.modulation_depth * (
                1.0 - np.cos(2.0 * np.pi * self.modulation_hz * times)
            )
        return env

    def read(self, start_sample: int, n: int) -> np.ndarray:
        """Evaluate the pulsed dry signal at absolute integer sample indices."""
        carrier = super().read(start_sample, n)
        if n == 0:
            return carrier
        times = np.arange(start_sample, start_sample + n, dtype=np.float64) / self.sample_rate
        return carrier * self.envelope(times)


def default_sources(sample_rate: float = 96_000.0, seed: int = 0) -> list[Source]:
    """Create two spatially separated, frequency-selectable compressor sources."""
    motor_bearing_pos = compressor_anchor_room_m("motor_end_cap", (0.0, 0.0, -2.0))
    hose_coupling_pos = compressor_anchor_room_m("hose_coupling", (-2.5, 0.0, 2.0))
    return [
        PulsedNoiseSource(
            motor_bearing_pos,
            sample_rate,
            12_000,
            20_000,
            amplitude=0.75,
            pulse_rate_hz=143.0,
            burst_duration_s=0.002,
            decay_s=0.00055,
            amplitude_jitter_db=3.0,
            timing_jitter_frac=0.05,
            modulation_hz=47.5,
            modulation_depth=0.25,
            seed=1701 + seed,
            label="motor bearing defect",
        ),
        NoiseSource(
            hose_coupling_pos,
            sample_rate,
            25_000,
            40_000,
            amplitude=0.245,
            seed=2903 + seed,
            label="hose coupling leak",
        ),
    ]
