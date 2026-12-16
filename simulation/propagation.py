"""Phase-coherent 1-D dry-buffer FFT propagation and ISO 9613-1 air absorption."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import fft as sp_fft

from .pose import RigidPose
from .room import SceneLike, get_paths
from .sources import Source

_CHUNK_SAMPLES = 1024
_M_PRE = 512
_M_POST = 512
_N_GUARD = 256
_EDGE_TAPER = 384
_PHASE_BLOCK = 64

# Precompute C^3 edge taper sin^4(pi*u/2) once at import time
_TAPER_WINDOW = np.sin(0.5 * np.pi * np.arange(_EDGE_TAPER, dtype=np.float64) / _EDGE_TAPER) ** 4


def air_absorption_db_per_m(
    freqs_hz: np.ndarray | float,
    temperature_c: float = 20.0,
    relative_humidity_pct: float = 50.0,
    pressure_kpa: float = 101.325,
) -> np.ndarray:
    """Compute ISO 9613-1 atmospheric sound attenuation in dB/m."""
    if relative_humidity_pct < 0.0 or relative_humidity_pct > 100.0:
        raise ValueError("relative_humidity_pct must be between 0 and 100")
    if pressure_kpa <= 0.0:
        raise ValueError("pressure_kpa must be positive")
    f = np.asarray(freqs_hz, dtype=np.float64)
    temp_k = float(temperature_c) + 273.15
    if temp_k <= 0.0:
        raise ValueError("temperature must be above absolute zero")

    t0 = 293.15
    t01 = 273.16
    p_rel = float(pressure_kpa) / 101.325
    t_rel = temp_k / t0

    # Saturation vapor pressure ratio and molar water vapor concentration (%)
    p_sat_ratio = 10.0 ** (-6.8346 * (t01 / temp_k) ** 1.261 + 4.6151)
    h = float(relative_humidity_pct) * p_sat_ratio / p_rel

    # Oxygen and nitrogen relaxation frequencies (Hz)
    f_ro = p_rel * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    f_rn = p_rel * (t_rel ** -0.5) * (
        9.0 + 280.0 * h * np.exp(-4.170 * (t_rel ** (-1.0 / 3.0) - 1.0))
    )

    f2 = f * f
    return 8.686 * f2 * (
        1.84e-11 / p_rel * np.sqrt(t_rel)
        + (t_rel ** -2.5) * (
            0.01275 * np.exp(-2239.1 / temp_k) / (f_ro + f2 / f_ro)
            + 0.1068 * np.exp(-3352.0 / temp_k) / (f_rn + f2 / f_rn)
        )
    )


@dataclass(frozen=True)
class DiffuseNoiseField:
    """Isotropic 3-D diffuse ambient noise modeled by seeded far-field plane waves."""

    directions: np.ndarray     # (n_dirs, 3) unit propagation vectors
    frequencies_hz: np.ndarray # (n_total,) frequencies in Hz
    amplitudes: np.ndarray     # (n_total,) complex amplitudes per wave component
    dir_indices: np.ndarray    # (n_total,) direction index for each frequency
    base_waves: np.ndarray     # (n_total, _CHUNK_SAMPLES) cached unit phasor tile

    @classmethod
    def create(
        cls,
        sample_rate: float,
        total_db_spl: float = 35.0,
        seed: int = 0,
        n_directions: int = 24,
        components_per_dir: int = 16,
        low_hz: float = 500.0,
        reference_pa: float = 20e-6,
    ) -> "DiffuseNoiseField":
        """Build a deterministic Fibonacci-sphere diffuse field with 1/sqrt(f) rolloff."""
        if total_db_spl <= -np.inf or n_directions < 1 or components_per_dir < 1:
            return cls(
                np.zeros((0, 3)),
                np.zeros(0),
                np.zeros(0, dtype=complex),
                np.zeros(0, dtype=int),
                np.zeros((0, _CHUNK_SAMPLES), dtype=complex),
            )
        # Fibonacci lattice gives quasi-uniform directional coverage for sinc(kd) spatial coherence
        indices = np.arange(n_directions, dtype=float) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / n_directions)
        theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
        directions = np.column_stack((
            np.sin(phi) * np.cos(theta),
            np.sin(phi) * np.sin(theta),
            np.cos(phi),
        ))

        rng = np.random.default_rng(seed)
        high_hz = 0.48 * sample_rate
        total_comps = n_directions * components_per_dir
        frequencies = rng.uniform(low_hz, high_hz, total_comps)
        phases = rng.uniform(0.0, 2.0 * np.pi, total_comps)
        dir_indices = np.repeat(np.arange(n_directions, dtype=int), components_per_dir)

        # Gentle 1/sqrt(f) (-3 dB/oct) ambient spectral tilt normalized to target total RMS
        weights = 1.0 / np.sqrt(frequencies)
        target_rms = reference_pa * 10.0 ** (total_db_spl / 20.0)
        scale = target_rms * np.sqrt(2.0 / np.sum(weights**2))
        amplitudes = scale * weights * np.exp(1j * phases)
        base_dt = np.arange(_CHUNK_SAMPLES, dtype=np.float64) / sample_rate
        base_waves = np.exp(2j * np.pi * frequencies[:, None] * base_dt).astype(np.complex64)
        return cls(directions, frequencies, amplitudes, dir_indices, base_waves)


def _eval_harmonic_chunks(
    transfer: np.ndarray,
    frequencies: np.ndarray,
    sample_rate: float,
    start_sample: int,
    sample_count: int,
    output: np.ndarray,
    base_waves: np.ndarray | None = None,
) -> None:
    """Evaluate Re(transfer @ exp(2j*pi*f*t)) across blocks using one base phasor tile."""
    if not frequencies.size or sample_count < 1:
        return
    if base_waves is None or base_waves.shape[1] < min(_CHUNK_SAMPLES, sample_count):
        base_dt = np.arange(min(_CHUNK_SAMPLES, sample_count), dtype=np.float64) / sample_rate
        base_waves = np.exp(2j * np.pi * frequencies[:, None] * base_dt).astype(np.complex64)
    transfer_c64 = np.ascontiguousarray(transfer, dtype=np.complex64)
    for start in range(0, sample_count, _CHUNK_SAMPLES):
        chunk_len = min(_CHUNK_SAMPLES, sample_count - start)
        t0 = (start_sample + start) / sample_rate
        start_phasor = np.exp(2j * np.pi * frequencies * t0).astype(np.complex64)
        waves = base_waves[:, :chunk_len] * start_phasor[:, None]
        output[:, start:start + chunk_len] += np.real(transfer_c64 @ waves)


def _path_geometry(
    image: np.ndarray,
    microphones: np.ndarray,
    array_forward: np.ndarray,
    front_baffle: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute mic distances and optional cardioid directivity weights for one image."""
    displacement = image - microphones
    distances = np.linalg.norm(displacement, axis=1)
    if np.any(distances < 1e-9):
        raise ValueError("source path intersects a microphone")
    if not front_baffle:
        return distances, np.ones_like(distances)
    cosines = np.sum(displacement * array_forward, axis=1) / distances
    return distances, 0.5 * (1.0 + np.clip(cosines, -1.0, 1.0))


@lru_cache(maxsize=16)
def _air_absorption_block_alpha(
    n_fft: int,
    sample_rate: float,
    temperature_c: float,
    relative_humidity_pct: float,
    pressure_kpa: float,
) -> np.ndarray:
    """Precompute ISO 9613-1 linear attenuation exponents at phase-block midpoints."""
    n_bins = n_fft // 2 + 1
    n_blocks = (n_bins + _PHASE_BLOCK - 1) // _PHASE_BLOCK
    df = sample_rate / n_fft
    block_freqs = np.minimum(
        (np.arange(n_blocks, dtype=np.float64) * _PHASE_BLOCK + 0.5 * (_PHASE_BLOCK - 1)) * df,
        0.5 * sample_rate,
    )
    return air_absorption_db_per_m(
        block_freqs, temperature_c, relative_humidity_pct, pressure_kpa
    ) * (np.log(10.0) / 20.0)


def _accumulate_transfer(
    images: np.ndarray,
    gains: np.ndarray,
    microphones: np.ndarray,
    array_forward: np.ndarray,
    front_baffle: bool,
    n_fft: int,
    sample_rate: float,
    speed_of_sound: float,
    air_absorption: bool,
    temperature_c: float,
    relative_humidity_pct: float,
    pressure_kpa: float,
    distances: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Build summed (n_mics, K) frequency-domain transfer matrix via batched matmul."""
    n_mics = len(microphones)
    n_bins = n_fft // 2 + 1
    df = sample_rate / n_fft

    if distances is None:
        disp = images[:, None, :] - microphones[None, :, :]
        distances = np.linalg.norm(disp, axis=2)
    else:
        disp = images[:, None, :] - microphones[None, :, :]
    if np.any(distances < 1e-9):
        raise ValueError("source path intersects a microphone")
    max_dist = float(distances.max())

    if front_baffle:
        cosines = np.sum(disp * array_forward, axis=2) / distances
        dir_gain = 0.5 * (1.0 + np.clip(cosines, -1.0, 1.0))
    else:
        dir_gain = np.ones_like(distances)

    # Use complex128 for single-path lossless precision tests; complex64 for fast multi-path rooms
    high_precision = len(images) == 1 and not air_absorption
    cdtype = np.complex128 if high_precision else np.complex64
    fdtype = np.float64 if high_precision else np.float32

    n_blocks = (n_bins + _PHASE_BLOCK - 1) // _PHASE_BLOCK
    k_small = np.arange(_PHASE_BLOCK, dtype=np.float64)
    k_big = np.arange(n_blocks, dtype=np.float64) * _PHASE_BLOCK
    w_d = (-2.0 * np.pi * df / speed_of_sound) * distances[:, :, None]  # (P, M, 1)

    # Separable 2-D phase matrices computed in float64 trig, then batched cgemm over P paths
    e_small = np.exp(1j * (w_d * k_small[None, None, :])).astype(cdtype)    # (P, M, B)
    e_big = np.exp(1j * (w_d * k_big[None, None, :])).astype(cdtype)        # (P, M, n_blocks)
    amps = (gains[:, None] * dir_gain / distances).astype(fdtype)           # (P, M)

    if air_absorption:
        alpha_ln_block = _air_absorption_block_alpha(
            n_fft, sample_rate, temperature_c, relative_humidity_pct, pressure_kpa
        )
        air_att = np.exp(-distances[:, :, None] * alpha_ln_block[None, None, :]).astype(fdtype)
        e_big *= amps[:, :, None] * air_att
    else:
        e_big *= amps[:, :, None]

    # Sum P paths in one batched BLAS matmul: (M, n_blocks, P) @ (M, P, B) -> (M, n_blocks*B)
    transfer = np.matmul(
        e_big.transpose(1, 2, 0), e_small.transpose(1, 0, 2)
    ).reshape(n_mics, n_blocks * _PHASE_BLOCK)[:, :n_bins].copy()
    transfer[:, -1] = transfer[:, -1].real
    return transfer, max_dist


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
    mic_gain_linear: np.ndarray | None = None,
    mic_phase_rad: np.ndarray | None = None,
    diffuse_field: DiffuseNoiseField | None = None,
    air_absorption: bool = False,
    temperature_c: float = 20.0,
    relative_humidity_pct: float = 50.0,
    pressure_kpa: float = 101.325,
) -> np.ndarray:
    """Synthesize microphone signals via 1-D dry-buffer evaluation and batched FFT delay.

    Each source is evaluated once in 1-D over ``[k0 - N_pre, k0 + N + M_post)``,
    transformed via ``rfft``, multiplied by the summed multi-path transfer matrix
    (exact fractional delays + optional ISO 9613-1 air absorption), and returned
    to time domain via a single batched ``irfft`` per source.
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

    n_mics = len(microphones_local)
    mic_cal = np.ones(n_mics, dtype=np.complex128)
    if mic_gain_linear is not None:
        mic_cal *= np.asarray(mic_gain_linear, dtype=float)
    if mic_phase_rad is not None:
        mic_cal *= np.exp(1j * np.asarray(mic_phase_rad, dtype=float))

    microphones = array_pose.transform_points(microphones_local)
    output = np.zeros((n_mics, sample_count), dtype=np.float64)

    for source in sources:
        images, gains = get_paths(scene, source.position, array_pose, max_order=max_order)
        # Pre-compute distances across all mics & image paths once
        disp = images[:, None, :] - microphones[None, :, :]
        distances = np.linalg.norm(disp, axis=2)
        tau_max = float(distances.max() / speed_of_sound)

        n_pre = int(np.ceil(tau_max * sample_rate)) + _M_PRE
        n_buf = n_pre + sample_count + _M_POST
        n_fft = 1 << (n_buf + _N_GUARD - 1).bit_length()

        # Synthesize mono source waveform once on causal history + active block + post margin
        dry_buf = source.read(start_sample - n_pre, n_buf)
        dry_buf[:_EDGE_TAPER] *= _TAPER_WINDOW
        dry_buf[-_EDGE_TAPER:] *= _TAPER_WINDOW[::-1]

        dry_spec = sp_fft.rfft(dry_buf, n=n_fft)
        transfer, _ = _accumulate_transfer(
            images, gains, microphones, array_pose.forward, front_baffle,
            n_fft, sample_rate, speed_of_sound, air_absorption,
            temperature_c, relative_humidity_pct, pressure_kpa,
            distances=distances,
        )
        transfer *= mic_cal.astype(transfer.dtype)[:, None]

        # Single batched inverse FFT yields all 64 mic channels simultaneously
        spec_in = dry_spec.astype(transfer.dtype)[None, :]
        y = sp_fft.irfft(transfer * spec_in, n=n_fft, axis=-1)
        output += y[:, n_pre:n_pre + sample_count]

    if diffuse_field is not None and diffuse_field.frequencies_hz.size:
        proj_m = microphones @ diffuse_field.directions.T
        wave_delays = proj_m[:, diffuse_field.dir_indices] / speed_of_sound
        diffuse_transfer = (
            mic_cal[:, None]
            * diffuse_field.amplitudes[None, :]
            * np.exp(2j * np.pi * diffuse_field.frequencies_hz[None, :] * wave_delays)
        )
        _eval_harmonic_chunks(
            diffuse_transfer,
            diffuse_field.frequencies_hz,
            sample_rate,
            start_sample,
            sample_count,
            output,
            base_waves=diffuse_field.base_waves,
        )

    if noise_std:
        output += np.random.default_rng(seed).normal(0, noise_std, size=output.shape)
    return output
