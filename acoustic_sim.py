"""Phase-coherent shoebox image-source acoustic simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from scipy import fft, signal

from array_geometry import SPEED_OF_SOUND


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
        return self.rotation @ np.asarray([0.0, 0.0, 1.0])

    def transform_points(self, local_points: np.ndarray) -> np.ndarray:
        points = np.asarray(local_points, dtype=float)
        return points @ self.rotation.T + self.translation

    def moved(
        self, yaw: float = 0.0, pitch: float = 0.0, local_delta: Sequence[float] = (0, 0, 0)
    ) -> "RigidPose":
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        yaw_rotation = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        pitch_rotation = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
        rotation = self.rotation @ yaw_rotation @ pitch_rotation
        translation = self.translation + rotation @ np.asarray(local_delta, dtype=float)
        return RigidPose(rotation, translation)


class SceneLike(Protocol):
    width: float
    height: float
    depth: float
    origin: np.ndarray
    wall_absorption: float

    @property
    def bounds(self) -> np.ndarray: ...


@dataclass(frozen=True)
class ShoeboxRoom:
    """Right-handed room: X right, Y up, Z forward from the camera."""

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
        half = np.asarray([self.width / 2.0, self.height / 2.0, self.depth / 2.0])
        return np.asarray([self.origin - half, self.origin + half])

    def contains(self, point: Sequence[float], tolerance: float = 1e-9) -> bool:
        point_array = np.asarray(point)
        low, high = self.bounds
        return bool(np.all(point_array >= low - tolerance) and np.all(point_array <= high + tolerance))


@dataclass(frozen=True)
class SoundSource:
    position: np.ndarray
    waveform: np.ndarray
    label: str = "source"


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


def bandlimited_noise(
    duration_s: float,
    sample_rate: float,
    low_hz: float,
    high_hz: float,
    amplitude: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Generate independent zero-mean band-limited white noise."""

    if not 0.0 <= low_hz < high_hz < sample_rate / 2.0:
        raise ValueError("Noise passband must lie strictly below Nyquist")
    samples = max(1, int(round(duration_s * sample_rate)))
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(samples)
    sos = signal.butter(
        6, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos"
    )
    filtered = signal.sosfiltfilt(sos, white)
    filtered /= np.sqrt(np.mean(filtered * filtered)) + np.finfo(float).tiny
    return amplitude * filtered


def tonal_plus_noise(
    duration_s: float,
    sample_rate: float,
    tone_hz: float,
    noise_low_hz: float,
    noise_high_hz: float,
    amplitude: float = 1.0,
    noise_ratio: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Create a repeatable ultrasonic tone with a broadband leakage component."""

    samples = max(1, int(round(duration_s * sample_rate)))
    time = np.arange(samples, dtype=float) / sample_rate
    tone = np.sqrt(2.0) * np.sin(2.0 * np.pi * tone_hz * time)
    noise = bandlimited_noise(
        duration_s, sample_rate, noise_low_hz, noise_high_hz, seed=seed
    )
    waveform = (tone + noise_ratio * noise) / np.sqrt(1.0 + noise_ratio**2)
    return amplitude * waveform


def default_sources(
    duration_s: float = 0.12,
    sample_rate: float = 96_000.0,
    room: ShoeboxRoom | None = None,
) -> list[SoundSource]:
    """Return the handoff's low-frequency distractor / ultrasonic leak preset."""

    del room
    low = bandlimited_noise(
        duration_s, sample_rate, 900.0, 2_100.0, amplitude=1.0, seed=1701
    )
    high = tonal_plus_noise(
        duration_s,
        sample_rate,
        30_000.0,
        22_000.0,
        38_000.0,
        amplitude=10.0 ** (-15.0 / 20.0),
        noise_ratio=0.12,
        seed=2903,
    )
    return [
        SoundSource(np.asarray([-1.15, 0.25, 0.70]), low, "low distractor"),
        SoundSource(np.asarray([1.10, -0.15, 1.20]), high, "ultrasonic leak"),
    ]


def synthesize_microphone_signals(
    sources: Sequence[SoundSource],
    microphone_coords_local_m: np.ndarray,
    array_pose: RigidPose,
    scene: SceneLike,
    sample_rate: float,
    max_order: int = 0,
    noise_std: float = 0.0,
    front_baffle: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize microphone channels with continuous, phase-coherent delays."""

    if not sources:
        raise ValueError("At least one source is required")
    local_mics = np.asarray(microphone_coords_local_m, dtype=float)
    if local_mics.ndim != 2 or local_mics.shape[1] != 3:
        raise ValueError("microphone_coords_local_m must have shape (channels, 3)")
    microphones = array_pose.transform_points(local_mics)
    waveform_lengths = {len(source.waveform) for source in sources}
    if len(waveform_lengths) != 1:
        raise ValueError("All dry source waveforms must have the same length")
    dry_length = waveform_lengths.pop()

    path_sets = [
        get_paths(scene, source.position, array_pose, max_order=max_order)
        for source in sources
    ]
    max_distance = max(
        float(
            np.linalg.norm(
                images[:, None, :] - microphones[None, :, :], axis=2
            ).max()
        )
        for images, _ in path_sets
    )
    padding = int(np.ceil(max_distance / SPEED_OF_SOUND * sample_rate)) + 32
    fft_length = fft.next_fast_len(dry_length + padding)
    frequencies_hz = fft.rfftfreq(fft_length, d=1.0 / sample_rate)
    angular_frequencies = 2.0 * np.pi * frequencies_hz
    microphone_spectrum = np.zeros(
        (microphones.shape[0], frequencies_hz.size), dtype=np.complex128
    )
    for source, (image_positions, image_gains) in zip(sources, path_sets):
        source_spectrum = fft.rfft(source.waveform, n=fft_length)
        transfer = np.zeros_like(microphone_spectrum)
        for image, gain in zip(image_positions, image_gains):
            displacement = image[None, :] - microphones
            distances = np.linalg.norm(displacement, axis=1)
            direction_gain = np.ones_like(distances)
            if front_baffle:
                cosines = np.sum(displacement * array_pose.forward, axis=1) / distances
                direction_gain = 0.5 * (1.0 + np.clip(cosines, -1.0, 1.0))
            transfer += (
                gain
                * direction_gain[:, None]
                / np.maximum(distances[:, None], 1e-9)
                * np.exp(
                    -1j
                    * angular_frequencies[None, :]
                    * distances[:, None]
                    / SPEED_OF_SOUND
                )
            )
        microphone_spectrum += source_spectrum[None, :] * transfer

    microphones_signal = fft.irfft(microphone_spectrum, n=fft_length, axis=1)
    if noise_std > 0.0:
        microphones_signal += np.random.default_rng(seed).normal(
            0.0, noise_std, size=microphones_signal.shape
        )
    return microphones_signal[: microphones.shape[0], :]


if __name__ == "__main__":
    from array_geometry import build_spiral_geometry

    room = ShoeboxRoom()
    geometry = build_spiral_geometry()
    pose = RigidPose.identity((0.0, 0.0, -room.depth / 2.0 + 0.25))
    channels = synthesize_microphone_signals(
        default_sources(0.03), geometry.active_coords_m, pose, room, 96_000.0
    )
    print(f"synthesized {channels.shape[0]} channels x {channels.shape[1]} samples")
