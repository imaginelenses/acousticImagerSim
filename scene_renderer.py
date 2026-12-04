"""Camera-aligned room rendering and optional Open3D inspection helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from acoustic_sim import RigidPose, ShoeboxRoom, SoundSource
from array_geometry import ArrayGeometry, build_faceplate_geometries
from beamformer import PinholeCamera


class SceneRenderer:
    def __init__(self, room: ShoeboxRoom, camera: PinholeCamera) -> None:
        self.room = room
        self.camera = camera

    def _room_lines(self) -> list[tuple[np.ndarray, np.ndarray]]:
        low, high = self.room.bounds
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

    def project(self, points: np.ndarray, pose: RigidPose) -> np.ndarray:
        return self.camera.project_world(np.asarray(points), pose)

    def _project_clipped_line(
        self, start_world: np.ndarray, end_world: np.ndarray, pose: RigidPose
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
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
        sources: Sequence[SoundSource],
        show_sources: bool = True,
    ) -> np.ndarray:
        image = Image.new("RGB", (self.camera.width_px, self.camera.height_px), (15, 19, 27))
        draw = ImageDraw.Draw(image, "RGB")
        lines = self._room_lines()
        for start, end in lines:
            clipped = self._project_clipped_line(start, end, pose)
            if clipped is not None:
                colour = (63, 76, 91) if end[2] == start[2] else (48, 61, 75)
                draw.line(clipped, fill=colour, width=2)
        if show_sources:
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
                        draw.text((x + 12, y - 7), source.label, fill=(225, 232, 240))
        return np.asarray(image)

    def render_depth(self, pose: RigidPose) -> np.ndarray:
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

    def build_open3d_geometries(self, sources: Sequence[SoundSource]) -> list[Any]:
        try:
            import open3d as o3d
        except ImportError as exc:
            raise RuntimeError("Open3D is required for 3D scene inspection") from exc
        lines = self._room_lines()
        points = np.asarray([point for line in lines for point in line])
        indices = np.arange(len(lines) * 2).reshape(-1, 2)
        room_lines = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(points),
            o3d.utility.Vector2iVector(indices),
        )
        room_lines.paint_uniform_color([0.35, 0.42, 0.50])
        geometries: list[Any] = [room_lines]
        for index, source in enumerate(sources):
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.075, resolution=20)
            sphere.translate(source.position)
            sphere.paint_uniform_color([1.0, 0.35 if index == 0 else 0.70, 0.08])
            geometries.append(sphere)
        return geometries


def inspect_open3d_scene(
    room: ShoeboxRoom,
    sources: Sequence[SoundSource],
    array_geometry: ArrayGeometry,
    pose: RigidPose,
) -> None:
    """Open an interactive 3D inspection window for the array and room."""

    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is not installed; use the 2D faceplate inspector") from exc
    renderer = SceneRenderer(room, PinholeCamera())
    geometries = renderer.build_open3d_geometries(sources)
    transform = np.eye(4)
    transform[:3, :3] = pose.rotation
    transform[:3, 3] = pose.translation
    array_geometries = build_faceplate_geometries(array_geometry)
    for geometry in array_geometries:
        geometry.transform(transform)
        geometries.append(geometry)
    o3d.visualization.draw_geometries(
        geometries,
        window_name="Virtual acoustic imager - 3D array and room",
        width=1100,
        height=760,
    )


def blend_heatmap(
    rgb: np.ndarray,
    normalized_heatmap: np.ndarray,
    alpha_map: np.ndarray,
    opacity: float = 0.78,
) -> np.ndarray:
    """Bicubically blend an inferno-like heatmap onto an RGB camera frame."""

    values = np.clip(normalized_heatmap, 0.0, 1.0)
    alpha = np.clip(alpha_map * opacity, 0.0, 1.0)
    heatmap_image = _inferno_rgb(values)
    heatmap = np.asarray(
        Image.fromarray(heatmap_image).resize(
            (rgb.shape[1], rgb.shape[0]), resample=Image.Resampling.BICUBIC
        )
    ).astype(float)
    alpha_image = np.asarray(
        Image.fromarray(np.uint8(alpha * 255.0)).resize(
            (rgb.shape[1], rgb.shape[0]), resample=Image.Resampling.BICUBIC
        )
    )[..., None] / 255.0
    return np.uint8(np.clip(rgb * (1.0 - alpha_image) + heatmap * alpha_image, 0.0, 255.0))


def draw_db_colorbar(
    rgb: np.ndarray, dynamic_range_db: float, ceiling_db: float
) -> np.ndarray:
    """Overlay a compact vertical peak-relative dB scale."""

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    bar_width = 18
    bar_height = 180
    x = width - 48
    y = 18
    draw.rounded_rectangle(
        (x - 8, y - 8, width - 8, y + bar_height + 10),
        radius=7,
        fill=(4, 7, 11, 205),
    )
    gradient = _inferno_rgb(np.linspace(1.0, 0.0, bar_height))[:, None, :]
    image.paste(
        Image.fromarray(np.repeat(gradient, bar_width, axis=1)),
        (x, y),
    )
    floor = ceiling_db - dynamic_range_db
    for label, offset in (
        (f"{ceiling_db:>4.0f}", y - 5),
        (f"{ceiling_db - dynamic_range_db / 2.0:>4.0f}", y + bar_height // 2 - 5),
        (f"{floor:>4.0f}", y + bar_height - 5),
    ):
        draw.text((x - 31, offset), label, fill=(235, 240, 245, 255))
    draw.text((x - 30, y + bar_height + 12), "dB", fill=(235, 240, 245, 255))
    return np.asarray(image)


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


def _inferno_rgb(values: np.ndarray) -> np.ndarray:
    stops = np.asarray(
        [
            [0, 0, 4],
            [87, 16, 110],
            [188, 55, 84],
            [249, 142, 9],
            [252, 255, 164],
        ],
        dtype=float,
    )
    positions = np.linspace(0.0, 1.0, len(stops))
    channels = [
        np.interp(values, positions, stops[:, channel])
        for channel in range(3)
    ]
    return np.uint8(np.stack(channels, axis=-1))


if __name__ == "__main__":
    room = ShoeboxRoom()
    renderer = SceneRenderer(room, PinholeCamera())
    pose = RigidPose.identity((0.0, 0.0, -1.25))
    sources = [
        SoundSource(np.asarray([0.0, 0.0, 0.8]), np.asarray([0.0]), "test")
    ]
    Image.fromarray(renderer.render_rgb(pose, sources)).save("camera_preview.png")
