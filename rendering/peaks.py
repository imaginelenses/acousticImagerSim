"""Detect and draw acoustic peaks from the beamformer's linear power map."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from imager.beamformer import REFERENCE_PRESSURE_PA


@dataclass(frozen=True)
class AcousticPeak:
    row: int
    col: int
    level_db_spl: float


def detect_peaks(power: np.ndarray, min_db_spl: float, separation_cells: float,
                 max_peaks: int = 6) -> list[AcousticPeak]:
    """Find thresholded local maxima, suppressing neighbors in grid coordinates."""
    if power.ndim != 2 or not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError("power must be a finite nonnegative 2-D map")
    if not np.isfinite(min_db_spl) or separation_cells <= 0 or max_peaks < 1:
        raise ValueError("invalid peak threshold, separation, or count")

    threshold = REFERENCE_PRESSURE_PA**2 * 10.0 ** (min_db_spl / 10.0)
    maxima = (power >= threshold) & (power > 0) & (
        power == ndimage.maximum_filter(power, size=3, mode="constant", cval=-np.inf)
    )
    regions, count = ndimage.label(maxima, structure=np.ones((3, 3)))
    candidates = []
    for region_id in range(1, count + 1):
        positions = np.argwhere(regions == region_id)
        center = positions.mean(axis=0)
        row, col = positions[np.argmin(np.sum((positions - center) ** 2, axis=1))]
        candidates.append((float(power[row, col]), int(row), int(col)))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    peaks: list[AcousticPeak] = []
    for value, row, col in candidates:
        if all((row - peak.row) ** 2 + (col - peak.col) ** 2 >= separation_cells**2
               for peak in peaks):
            peaks.append(AcousticPeak(row, col, float(10 * np.log10(value / REFERENCE_PRESSURE_PA**2))))
            if len(peaks) == max_peaks:
                break
    return peaks


def draw_peaks(rgb: np.ndarray, peaks: list[AcousticPeak], grid_shape: tuple[int, int]) -> np.ndarray:
    """Draw cyan acoustic markers, distinct from orange ground-truth sources."""
    if not peaks:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    rows, cols = grid_shape
    for peak in peaks:
        x = round((peak.col + 0.5) * width / cols - 0.5)
        y = round((peak.row + 0.5) * height / rows - 0.5)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(0, 0, 0), width=3)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=(50, 235, 255), width=1)
        draw.line((x - 9, y, x + 9, y), fill=(50, 235, 255), width=1)
        draw.line((x, y - 9, x, y + 9), fill=(50, 235, 255), width=1)
        label = f"{peak.level_db_spl:.1f} dB SPL at array"
        left, top, right, bottom = draw.textbbox((0, 0), label)
        text_width, text_height = right - left, bottom - top
        tx = max(1, min(x + 10, width - text_width - 3))
        ty = max(1, min(y - text_height - 7, height - text_height - 3))
        draw.rectangle((tx - 2, ty - 1, tx + text_width + 2, ty + text_height + 2),
                       fill=(5, 15, 20))
        draw.text((tx - left, ty - top), label, fill=(90, 245, 255))
    return np.asarray(image)
