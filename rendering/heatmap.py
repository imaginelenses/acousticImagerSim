"""Manual absolute SPL mapping, interpolation, and compositing."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw

PALETTES: dict[str, np.ndarray] = {
    "Grayscale": np.asarray([[0, 0, 0], [255, 255, 255]], dtype=float),
    "Ironbow": np.asarray(
        [[0, 0, 0], [32, 0, 128], [140, 0, 160], [220, 40, 60], [250, 150, 0],
         [255, 230, 80], [255, 255, 255]], dtype=float),
    "Blue-Red": np.asarray(
        [[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]], dtype=float),
}
DEFAULT_PALETTE = "Blue-Red"


def palette_rgb(values: np.ndarray, palette: str = DEFAULT_PALETTE) -> np.ndarray:
    """Map normalized values in [0, 1] to uint8 RGB using a named palette."""

    if palette not in PALETTES:
        raise ValueError(f"Unknown palette {palette!r}; choose from {sorted(PALETTES)}")
    stops = PALETTES[palette]
    positions = np.linspace(0.0, 1.0, len(stops))
    clipped = np.clip(values, 0.0, 1.0)
    channels = [np.interp(clipped, positions, stops[:, c]) for c in range(3)]
    return np.uint8(np.round(np.stack(channels, axis=-1)))


def apply_dynamic_range(
    map_db: np.ndarray,
    min_db_spl: float,
    max_db_spl: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map absolute SPL to a fixed palette; only values below Min are hidden."""

    if not np.isfinite(min_db_spl) or not np.isfinite(max_db_spl) or max_db_spl - min_db_spl < 3:
        raise ValueError("Max dB SPL must be at least 3 dB above Min")
    if np.any(np.isnan(map_db)):
        raise ValueError("SPL map must not contain NaN")
    normalized = np.clip((map_db - min_db_spl) / (max_db_spl - min_db_spl), 0.0, 1.0)
    alpha = (map_db >= min_db_spl).astype(float)
    return normalized, alpha


def resize_power_map(power_map: np.ndarray, width: int, height: int) -> np.ndarray:
    """Interpolate signed linear estimates before clipping to physical power."""
    if not np.all(np.isfinite(power_map)):
        raise ValueError("power map must contain finite values")
    resized = np.asarray(
        Image.fromarray(power_map.astype(np.float32)).resize(
            (width, height), resample=Image.Resampling.BILINEAR
        )
    )
    return np.maximum(resized, 0.0)


def blend_heatmap(
    rgb: np.ndarray,
    normalized_heatmap: np.ndarray,
    alpha_map: np.ndarray,
    palette: str = DEFAULT_PALETTE,
) -> np.ndarray:
    """Overlay full palette colors only where alpha is nonzero."""

    if normalized_heatmap.shape != rgb.shape[:2] or alpha_map.shape != rgb.shape[:2]:
        raise ValueError("heatmap and alpha dimensions must match the camera frame")
    active = alpha_map > 0.0
    if not np.any(active):
        return rgb.copy()
    result = rgb.copy()
    values = np.clip(normalized_heatmap[active], 0.0, 1.0)
    alpha = np.clip(alpha_map[active], 0.0, 1.0)[:, None]
    mapped = palette_rgb(values, palette).astype(float)
    result[active] = np.uint8(
        np.clip(rgb[active] * (1.0 - alpha) + mapped * alpha, 0.0, 255.0)
    )
    return result


def draw_db_colorbar(
    rgb: np.ndarray, min_db_spl: float, max_db_spl: float,
    palette: str = DEFAULT_PALETTE,
) -> np.ndarray:
    """Overlay a compact vertical absolute dB SPL scale."""

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    width = image.width
    bar_width = 18
    bar_height = 180
    x = width - 48
    y = 18
    draw.rounded_rectangle(
        (x - 8, y - 8, width - 8, y + bar_height + 10),
        radius=7,
        fill=(4, 7, 11, 205),
    )
    gradient = palette_rgb(np.linspace(1.0, 0.0, bar_height), palette)[:, None, :]
    image.paste(
        Image.fromarray(np.repeat(gradient, bar_width, axis=1)),
        (x, y),
    )
    for label, offset in (
        (f"{max_db_spl:>4.0f}", y - 5),
        (f"{(min_db_spl + max_db_spl) / 2.0:>4.0f}", y + bar_height // 2 - 5),
        (f"{min_db_spl:>4.0f}", y + bar_height - 5),
    ):
        draw.text((x - 31, offset), label, fill=(235, 240, 245, 255))
    draw.text((x - 30, y + bar_height + 12), "dB SPL", fill=(235, 240, 245, 255))
    return np.asarray(image)
