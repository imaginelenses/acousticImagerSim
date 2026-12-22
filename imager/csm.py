"""Welch-averaged microphone cross-spectral matrices."""
from __future__ import annotations
import numpy as np
from scipy import fft


def window_power_correction(block_size: int) -> float:
    """Return the inverse Hann equivalent noise bandwidth, in FFT bins.

    Coherent-gain normalization keeps line peaks block-size independent, while
    this factor preserves mean-square power when a window's leakage is summed
    across bins.
    """

    window = np.hanning(block_size)
    return float(np.sum(window) ** 2 / (block_size * np.sum(window**2)))


def _windowed_spectra(
    signals: np.ndarray, block_size: int, overlap: float
) -> tuple[np.ndarray, int]:
    """Compute coherent-gain rFFT spectra with shape (mics, blocks, freqs)."""
    if signals.ndim != 2 or signals.shape[0] == 0:
        raise ValueError("microphone_signals must be a nonempty channels x samples array")
    if not 64 <= block_size <= 8192 or block_size > signals.shape[1]:
        raise ValueError("block_size must be between 64 and 8192 and not exceed the signal length")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    hop = max(1, int(block_size * (1.0 - overlap)))
    # Zero-copy strided view across overlapping time segments
    blocks = np.lib.stride_tricks.sliding_window_view(signals, block_size, axis=1)[:, ::hop, :]
    n_blocks = blocks.shape[1]
    window = np.hanning(block_size)
    # The coherent gain preserves a bin-centred sinusoid's peak amplitude.
    # A one-sided factor is applied by consumers when converting complex
    # spectra/CSMs to real mean-square power.
    norm = np.sum(window) + np.finfo(float).tiny
    spectra = fft.rfft(blocks * window[None, None, :], axis=2) / norm
    return spectra, n_blocks


def compute_csm(
    microphone_signals: np.ndarray,
    sample_rate: float,
    block_size: int = 512,
    overlap: float = 0.5,
    diagonal_removal: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute a Welch-averaged channel CSM for every rFFT bin.

    Entries are complex two-sided amplitude cross-products. Callers that
    convert an entry to line power must apply the rFFT one-sided factor. For
    integrated band power, also apply ``window_power_correction`` to each bin.
    """

    signals = np.asarray(microphone_signals, dtype=float)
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
    """Return a coherent-gain one-sided line spectrum.

    The line-power estimates are averaged across Welch blocks and microphones.
    A sinusoid centred on an rFFT bin reports its original mean-square pressure
    regardless of block size; DC and Nyquist remain single-sided bins. Multiply
    a sum of bins by ``window_power_correction`` to estimate band power.
    """

    signals = np.asarray(microphone_signals, dtype=float)
    spectra, _ = _windowed_spectra(signals, block_size, overlap)
    power = np.mean(spectra.real**2 + spectra.imag**2, axis=(0, 1))
    if power.size > 1:
        if block_size % 2 == 0:
            power[1:-1] *= 2.0
        else:
            power[1:] *= 2.0
    return power
