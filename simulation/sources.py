"""Repeatable mathematical sources defined at every absolute sample time.

Each source is a sum of sinusoids. Its complex amplitudes allow propagation to
apply an exact continuous delay to every frequency without block boundaries or
looped audio buffers. Seeded phases and frequencies give repeatable noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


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

    def read(self, start_sample: int, n: int) -> np.ndarray:
        """Evaluate the dry signal at absolute integer sample indices."""
        if n < 0:
            raise ValueError("sample count must be non-negative")
        indices = np.arange(start_sample, start_sample + n, dtype=np.int64)
        result = np.empty(n, dtype=float)
        for start in range(0, n, 1024):
            times = indices[start:start + 1024] / self.sample_rate
            waves = np.exp(2j * np.pi * self.frequencies_hz[:, None] * times)
            result[start:start + len(times)] = np.real(self.amplitudes @ waves)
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


def default_sources(sample_rate: float = 96_000.0, seed: int = 0) -> list[Source]:
    """Create two spatially separated, frequency-selectable sources."""
    return [
        NoiseSource([-0.75, 0.20, 0.70], sample_rate, 14_000, 17_000,
                    amplitude=10 ** (-16 / 20), seed=1701 + seed,
                    label="mid-band source"),
        ToneNoiseSource([0.80, -0.15, 1.20], sample_rate, 30_000, 22_000, 38_000,
                        amplitude=10 ** (-15 / 20), seed=2903 + seed,
                        label="ultrasonic leak"),
    ]
