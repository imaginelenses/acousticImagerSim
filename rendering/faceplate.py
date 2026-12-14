"""Pillow illustration of the microphone faceplate."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw
from imager.array import MicArray

def render_faceplate_image(geometry: MicArray, size: int = 700) -> np.ndarray:
    """Render an RGB top-down schematic of the 64-active spiral faceplate."""

    outline = geometry.faceplate_outline_xy
    scale = 0.94 * size / float(np.ptp(outline, axis=0).max())
    center = np.asarray([size / 2.0, size / 2.0])
    image = Image.new("RGB", (size, size), (20, 23, 28))
    draw = ImageDraw.Draw(image)
    polygon = [
        tuple(center + point[:2] * scale * np.asarray([1.0, -1.0]))
        for point in outline
    ]
    border_width = max(1, round(3 * size / 700.0))
    draw.polygon(polygon, fill=(74, 81, 90), outline=(180, 190, 202), width=border_width)
    active_radius = max(2, round(5 * size / 700.0))
    dummy_radius = max(2, round(5 * size / 700.0))
    for node in geometry.nodes:
        x, y = center + node.xyz[:2] * scale * np.asarray([1.0, -1.0])
        radius = active_radius if node.active else dummy_radius
        fill = (145, 154, 166) if node.active else (7, 10, 14) 
        outline_colour = (70, 220, 230) if node.active else (220, 225, 230)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=fill,
            outline=outline_colour,
            width=1,
        )
    keepout = geometry.r_min_m * 0.5 * scale
    draw.ellipse(
        (center[0] - keepout, center[1] - keepout, center[0] + keepout, center[1] + keepout),
        outline=(240, 160, 50),
        width=border_width,
    )
    return np.asarray(image)
