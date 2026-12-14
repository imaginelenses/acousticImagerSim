"""Welch-averaged microphone cross-spectral matrices."""
from __future__ import annotations
import numpy as np
from scipy import fft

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


def compute_autospectrum(
    microphone_signals: np.ndarray, block_size: int = 512, overlap: float = 0.5
) -> np.ndarray:
    """Welch mean-square spectrum per FFT bin, averaged over all microphones."""

    signals = np.asarray(microphone_signals, dtype=float)
    hop = max(1, int(block_size * (1.0 - overlap)))
    starts = np.arange(0, signals.shape[1] - block_size + 1, hop)
    window = np.hanning(block_size)
    blocks = np.stack([signals[:, start : start + block_size] for start in starts], axis=1)
    spectra = fft.rfft(blocks * window[None, None, :], axis=2) / (np.linalg.norm(window) + np.finfo(float).tiny)
    return np.mean(np.abs(spectra) ** 2, axis=(0, 1))
