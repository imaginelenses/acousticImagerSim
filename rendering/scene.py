"""Scene rendering using a shared device camera model and ModernGL PBR compressor."""
from __future__ import annotations
from collections.abc import Sequence
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
from imager.camera import PinholeCamera
from rendering.compressor import CompressorGLRenderer
from simulation.pose import RigidPose
from simulation.room import ShoeboxRoom
from simulation.sources import Source


@lru_cache(maxsize=4)
def _get_gl_renderer(
    width: int,
    height: int,
    room_bounds_key: tuple[float, ...],
) -> CompressorGLRenderer:
    """Reuse one ModernGL context, mesh VBO, and texture set per viewport and room."""
    low = np.asarray(room_bounds_key[:3], dtype=float)
    high = np.asarray(room_bounds_key[3:], dtype=float)
    room = ShoeboxRoom(
        width=float(high[0] - low[0]),
        height=float(high[1] - low[1]),
        depth=float(high[2] - low[2]),
        origin=0.5 * (low + high),
    )
    lines = _build_room_lines(room)
    bounds = (
        (float(low[0]), float(low[1]), float(low[2])),
        (float(high[0]), float(high[1]), float(high[2])),
    )
    return CompressorGLRenderer(width, height, lines, room_bounds=bounds)


def _build_room_lines(room: ShoeboxRoom) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return room perimeter and grid-line segments in world coordinates."""

    low, high = room.bounds
    corners = np.asarray(
        [
            [x, y, z]
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    edges = []
    for first in range(len(corners)):
        for second in range(first + 1, len(corners)):
            changed = np.count_nonzero(corners[first] != corners[second])
            if changed == 1:
                edges.append((corners[first], corners[second]))
    for x in np.linspace(low[0], high[0], 7)[1:-1]:
        edges.append((np.asarray([x, low[1], low[2]]), np.asarray([x, low[1], high[2]])))
        edges.append((np.asarray([x, high[1], low[2]]), np.asarray([x, high[1], high[2]])))
        edges.append((np.asarray([x, low[1], high[2]]), np.asarray([x, high[1], high[2]])))
    for y in np.linspace(low[1], high[1], 7)[1:-1]:
        edges.append((np.asarray([low[0], y, high[2]]), np.asarray([high[0], y, high[2]])))
    for z in np.linspace(low[2], high[2], 6)[1:-1]:
        edges.append((np.asarray([low[0], low[1], z]), np.asarray([high[0], low[1], z])))
        edges.append((np.asarray([low[0], low[1], z]), np.asarray([low[0], high[1], z])))
        edges.append((np.asarray([high[0], low[1], z]), np.asarray([high[0], high[1], z])))
    return edges


class SceneRenderer:
    """Render a room from shared camera intrinsics and a movable array pose."""

    def __init__(self, room: ShoeboxRoom, camera: PinholeCamera) -> None:
        self.room = room
        self.camera = camera

    def _room_lines(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return room perimeter and grid-line segments in world coordinates."""
        return _build_room_lines(self.room)

    def project(self, points: np.ndarray, pose: RigidPose) -> np.ndarray:
        """Project room-space points with the camera's current pose."""

        return self.camera.project(pose.to_local(np.asarray(points)))

    def _project_clipped_line(
        self, start_world: np.ndarray, end_world: np.ndarray, pose: RigidPose
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Clip a room edge at the near plane and image rectangle."""

        local = (np.vstack((start_world, end_world)) - pose.translation) @ pose.rotation
        near = self.camera.near_m + 1e-6
        z0, z1 = float(local[0, 2]), float(local[1, 2])
        if z0 <= near and z1 <= near:
            return None
        if z0 <= near:
            t = (near - z0) / (z1 - z0)
            local[0] = local[0] + t * (local[1] - local[0])
        elif z1 <= near:
            t = (near - z1) / (z0 - z1)
            local[1] = local[1] + t * (local[0] - local[1])

        projected = local @ self.camera.intrinsics.T
        pixels = projected[:, :2] / local[:, 2:3]
        pixels[:, 1] = self.camera.height_px - pixels[:, 1]
        return _clip_segment_to_rect(
            float(pixels[0, 0]),
            float(pixels[0, 1]),
            float(pixels[1, 0]),
            float(pixels[1, 1]),
            self.camera.width_px - 1.0,
            self.camera.height_px - 1.0,
        )

    def render_rgb(
        self,
        pose: RigidPose,
        sources: Sequence[Source],
        show_sources: bool = True,
    ) -> np.ndarray:
        """Draw the room wireframe and textured compressor into an RGB frame."""

        bounds_key = tuple(float(v) for v in np.round(self.room.bounds.ravel(), 6))
        gl_renderer = _get_gl_renderer(
            self.camera.width_px, self.camera.height_px, bounds_key
        )
        frame = gl_renderer.render(self.camera, pose)
        return self.draw_sources(frame, pose, sources) if show_sources else frame

    def draw_sources(self, rgb: np.ndarray, pose: RigidPose, sources: Sequence[Source]) -> np.ndarray:
        """Draw optional known-source validation markers over an existing frame."""
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image, "RGB")
        for source in sources:
            pixel = self.project(np.asarray([source.position]), pose)[0]
            if np.all(np.isfinite(pixel)):
                x, y = (int(pixel[0]), int(pixel[1]))
                if 0 <= x < self.camera.width_px and 0 <= y < self.camera.height_px:
                    radius = 9
                    draw.ellipse(
                        (x - radius, y - radius, x + radius, y + radius),
                        fill=(238, 157, 58),
                        outline=(255, 225, 170),
                        width=2,
                    )
                    draw.text((x + 12, y - 7), f"truth: {source.label}", fill=(255, 195, 110))
        return np.asarray(image)

    def render_depth(self, pose: RigidPose) -> np.ndarray:
        """Produce a simple depth approximation for the front/back room planes."""

        low, high = self.room.bounds
        depth = np.full((self.camera.height_px, self.camera.width_px), self.camera.far_m)
        for plane_z in (low[2], high[2]):
            projected = self.project(
                np.asarray(
                    [
                        [low[0], low[1], plane_z],
                        [high[0], low[1], plane_z],
                        [high[0], high[1], plane_z],
                        [low[0], high[1], plane_z],
                    ]
                ),
                pose,
            )
            if np.all(np.isfinite(projected)):
                mask = Image.new("L", (self.camera.width_px, self.camera.height_px), 0)
                ImageDraw.Draw(mask).polygon(
                    [tuple(map(int, point)) for point in projected],
                    fill=255,
                )
                local_z = plane_z - pose.translation[2]
                depth[np.asarray(mask) > 0] = np.minimum(
                    depth[np.asarray(mask) > 0], abs(local_z)
                )
        return depth

def _clip_segment_to_rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    max_x: float,
    max_y: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Clip a 2D line segment to [0, max_x] x [0, max_y] using Liang-Barsky."""

    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, max_x - x0), (-dy, y0), (dy, max_y - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
            continue
        r = q / p
        if p < 0.0:
            if r > t1:
                return None
            t0 = max(t0, r)
        else:
            if r < t0:
                return None
            t1 = min(t1, r)
    return (
        (int(round(x0 + t0 * dx)), int(round(y0 + t0 * dy))),
        (int(round(x0 + t1 * dx)), int(round(y0 + t1 * dy))),
    )
