"""Phase-coherent, random-access propagation from sources to microphones."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .pose import RigidPose
from .room import SceneLike, get_paths
from .sources import Source


def synthesize_block(
    sources: Sequence[Source],
    microphone_coords_local_m: np.ndarray,
    array_pose: RigidPose,
    scene: SceneLike,
    sample_rate: float,
    start_sample: int,
    sample_count: int,
    max_order: int = 0,
    noise_std: float = 0.0,
    front_baffle: bool = False,
    seed: int | Sequence[int] = 0,
    speed_of_sound: float = 343.0,
) -> np.ndarray:
    """Evaluate every image path with its exact fractional propagation delay.

    The sources are finite sums of sinusoids, so their phase shifts can be
    applied analytically instead of padding independent FFT blocks. This makes
    adjacent static-pose blocks equal to a single longer synthesis.
    """
    microphones_local = np.asarray(microphone_coords_local_m, dtype=float)
    if not sources:
        raise ValueError("at least one source is required")
    if microphones_local.ndim != 2 or microphones_local.shape[1] != 3 or not len(microphones_local):
        raise ValueError("microphone coordinates must have shape (channels, 3)")
    if sample_rate <= 0 or speed_of_sound <= 0 or sample_count < 1 or noise_std < 0:
        raise ValueError("invalid sampling, propagation, or noise parameters")
    if any(source.sample_rate != sample_rate for source in sources):
        raise ValueError("all source sample rates must match the simulation")
    microphones = array_pose.transform_points(microphones_local)
    output = np.zeros((len(microphones), sample_count))
    for source in sources:
        images, gains = get_paths(scene, source.position, array_pose, max_order=max_order)
        frequencies = source.frequencies_hz
        transfer = np.zeros((len(microphones), len(frequencies)), dtype=complex)
        for image, gain in zip(images, gains):
            displacement = image - microphones
            distances = np.linalg.norm(displacement, axis=1)
            if np.any(distances < 1e-9):
                raise ValueError("source path intersects a microphone")
            direction_gain = np.ones_like(distances)
            if front_baffle:
                cosines = displacement @ array_pose.forward / distances
                direction_gain = 0.5 * (1 + np.clip(cosines, -1, 1))
            transfer += (gain * direction_gain / distances)[:, None] * np.exp(
                -2j * np.pi * distances[:, None] * frequencies / speed_of_sound
            )
        transfer *= source.amplitudes[None, :]
        for start in range(0, sample_count, 1024):
            indices = np.arange(start_sample + start, start_sample + min(start + 1024, sample_count))
            waves = np.exp(2j * np.pi * frequencies[:, None] * (indices / sample_rate))
            output[:, start:start + len(indices)] += np.real(transfer @ waves)
    if noise_std:
        output += np.random.default_rng(seed).normal(0, noise_std, size=output.shape)
    return output
