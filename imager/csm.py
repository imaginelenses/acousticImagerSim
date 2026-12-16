"""Welch-averaged microphone cross-spectral matrices."""
from __future__ import annotations
import numpy as np
from scipy import fft

def _windowed_spectra(
    signals: np.ndarray, block_size: int, overlap: float
) -> tuple[np.ndarray, int]:
    """Compute Welch-windowed rFFT spectra with shape (mics, blocks, freqs)."""
    hop = max(1, int(block_size * (1.0 - overlap)))
    if signals.shape[1] < block_size:
        raise ValueError("Signal is too short for one Welch block")
    # Zero-copy strided view across overlapping time segments
    blocks = np.lib.stride_tricks.sliding_window_view(signals, block_size, axis=1)[:, ::hop, :]
    n_blocks = blocks.shape[1]
    if n_blocks == 0:
        raise ValueError("Signal is too short for one Welch block")
    window = np.hanning(block_size)
    norm = np.linalg.norm(window) + np.finfo(float).tiny
    spectra = fft.rfft(blocks * window[None, None, :], axis=2) / norm
    return spectra, n_blocks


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

    spectra, n_blocks = _windowed_spectra(signals, block_size, overlap)
    # Batched BLAS matrix multiply across frequency bins: C(f) = S(f) @ S(f)^H / n_blocks
    spec_fmb = np.ascontiguousarray(spectra.transpose(2, 0, 1))
    csm = np.matmul(spec_fmb, spec_fmb.conj().transpose(0, 2, 1)).transpose(1, 2, 0)
    csm /= n_blocks
    if diagonal_removal:
        diagonal = np.arange(signals.shape[0])
        csm[diagonal, diagonal, :] = 0.0
    frequencies = fft.rfftfreq(block_size, d=1.0 / sample_rate)
    return csm, frequencies, n_blocks


def compute_autospectrum(
    microphone_signals: np.ndarray, block_size: int = 512, overlap: float = 0.5
) -> np.ndarray:
    """Welch mean-square spectrum per FFT bin, averaged over all microphones."""

    signals = np.asarray(microphone_signals, dtype=float)
    spectra, _ = _windowed_spectra(signals, block_size, overlap)
    return np.mean(spectra.real**2 + spectra.imag**2, axis=(0, 1))
