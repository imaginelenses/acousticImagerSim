"""Parametric geometry for the Phase 1 sparse spiral microphone array."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


SPEED_OF_SOUND = 343.0
SAMPLE_RATE = 96_000.0


@dataclass(frozen=True)
class SpiralNode:
    arm: int
    index: int
    radius: float
    angle: float
    xyz: np.ndarray
    active: bool


@dataclass(frozen=True)
class ArrayGeometry:
    nodes: tuple[SpiralNode, ...]
    active_coords_m: np.ndarray
    dummy_coords_m: np.ndarray
    all_coords_m: np.ndarray
    occupancy: np.ndarray
    seed: int

    @property
    def max_active_aperture_m(self) -> float:
        points = self.active_coords_m[:, :2]
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        return float(distances.max())

    def as_dict(self) -> dict[str, Any]:
        return {
            "units": "metres",
            "seed": self.seed,
            "active_count": int(self.active_coords_m.shape[0]),
            "dummy_count": int(self.dummy_coords_m.shape[0]),
            "max_active_aperture_m": self.max_active_aperture_m,
            "occupancy": self.occupancy.astype(int).tolist(),
            "nodes": [
                {
                    "arm": node.arm,
                    "index": node.index,
                    "active": node.active,
                    "x": float(node.xyz[0]),
                    "y": float(node.xyz[1]),
                    "z": float(node.xyz[2]),
                }
                for node in self.nodes
            ],
        }

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")


def _inside_chamfered_octagon(xy_m: np.ndarray) -> np.ndarray:
    """Return points inside the 91 x 87 mm faceplate with 10 mm corner cuts."""

    half_width = 0.0455
    half_height = 0.0435
    corner_cut = 0.0100
    x = np.abs(xy_m[:, 0])
    y = np.abs(xy_m[:, 1])
    return (
        (x <= half_width)
        & (y <= half_height)
        & (x + y <= half_width + half_height - corner_cut)
    )


def build_spiral_geometry(seed: int = 20250308) -> ArrayGeometry:
    """Create the fixed 104-node lattice and deterministic 64-port occupancy."""

    rng = np.random.default_rng(seed)
    radii = []
    angles = []
    node_keys = []
    max_nodes = 14
    for arm in range(8):
        count = 14 if arm % 2 else 12
        for index in range(count):
            radius = 0.0085 + 0.0022 * index
            angle = 2.0 * np.pi * arm / 8.0 + 0.14 * index - 0.25
            radii.append(radius)
            angles.append(angle)
            node_keys.append((arm, index))

    radii_array = np.asarray(radii)
    angles_array = np.asarray(angles)
    coords = np.column_stack(
        (
            radii_array * np.cos(angles_array),
            radii_array * np.sin(angles_array),
            np.zeros_like(radii_array),
        )
    )
    selected: set[tuple[int, int]] = set()

    # Thirty-one of the 32 inner ports are active, retaining a dense centre.
    inner = [key for key in node_keys if key[1] <= 3]
    inner_scores = rng.random(len(inner))
    selected.update(inner[index] for index in np.argsort(inner_scores)[:31])

    # Select 23 pseudo-random mid-band positions.
    mid = [key for key in node_keys if 4 <= key[1] <= 8]
    mid_scores = rng.random(len(mid))
    mid_indices = np.lexsort(
        (np.asarray(mid)[:, 1], np.asarray(mid)[:, 0], mid_scores)
    )
    selected.update(mid[index] for index in mid_indices[:23])

    # Always retain all eight n=12/13 corner ports for maximum aperture.
    selected.update((arm, index) for arm in (1, 3, 5, 7) for index in (12, 13))
    outer_remaining = [
        key for key in node_keys if key[1] >= 9 and key not in selected
    ]
    outer_scores = rng.random(len(outer_remaining))
    selected.update(
        outer_remaining[index] for index in np.argsort(outer_scores)[:2]
    )

    occupancy = np.zeros((8, max_nodes), dtype=bool)
    for arm, index in selected:
        occupancy[arm, index] = True

    nodes = tuple(
        SpiralNode(
            arm=key[0],
            index=key[1],
            radius=float(radius),
            angle=float(angle),
            xyz=point.copy(),
            active=key in selected,
        )
        for key, radius, angle, point in zip(
            node_keys, radii_array, angles_array, coords
        )
    )
    active_coords = np.asarray([node.xyz for node in nodes if node.active])
    dummy_coords = np.asarray([node.xyz for node in nodes if not node.active])
    all_coords = np.asarray([node.xyz for node in nodes])
    result = ArrayGeometry(
        nodes=nodes,
        active_coords_m=active_coords,
        dummy_coords_m=dummy_coords,
        all_coords_m=all_coords,
        occupancy=occupancy,
        seed=seed,
    )
    _validate_geometry(result)
    return result


def _validate_geometry(geometry: ArrayGeometry) -> None:
    if len(geometry.nodes) != 104:
        raise AssertionError(f"Expected 104 lattice nodes, got {len(geometry.nodes)}")
    if geometry.active_coords_m.shape != (64, 3):
        raise AssertionError(
            f"Expected 64 active ports, got {geometry.active_coords_m.shape[0]}"
        )
    if geometry.dummy_coords_m.shape != (40, 3):
        raise AssertionError(
            f"Expected 40 dummy dimples, got {geometry.dummy_coords_m.shape[0]}"
        )
    radii = np.linalg.norm(geometry.all_coords_m[:, :2], axis=1)
    if np.any(radii < 0.0085 - 1e-12):
        raise AssertionError("A lattice node overlaps the central camera keep-out")
    if not np.all(_inside_chamfered_octagon(geometry.all_coords_m[:, :2])):
        raise AssertionError("A lattice node lies outside the chamfered housing")
    if not 0.074 <= geometry.max_active_aperture_m <= 0.076:
        raise AssertionError(
            f"Active aperture is outside 74-76 mm: "
            f"{geometry.max_active_aperture_m * 1000:.3f} mm"
        )


def chamfered_rectangle_xy(
    width: float = 0.091,
    height: float = 0.087,
    chamfer: float = 0.010,
) -> np.ndarray:
    """Clockwise outline of the faceplate, viewed from the +Z camera side."""

    x = width / 2.0
    y = height / 2.0
    return np.asarray(
        [
            [-x + chamfer, -y],
            [x - chamfer, -y],
            [x, -y + chamfer],
            [x, y - chamfer],
            [x - chamfer, y],
            [-x + chamfer, y],
            [-x, y - chamfer],
            [-x, -y + chamfer],
        ]
    )


def build_faceplate_geometries(
    geometry: ArrayGeometry,
) -> list[Any]:
    """Build inspectable Open3D geometry for the 64 active/40 dummy faceplate."""

    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for 3D inspection; install requirements.txt"
        ) from exc

    outline = chamfered_rectangle_xy()
    plate_vertices = np.column_stack((outline, np.full(8, -0.002)))
    plate_mesh = o3d.geometry.TriangleMesh()
    plate_mesh.vertices = o3d.utility.Vector3dVector(plate_vertices)
    plate_mesh.triangles = o3d.utility.Vector3iVector(
        [(0, i, i + 1) for i in range(1, 7)]
    )
    plate_mesh.compute_vertex_normals()
    plate_mesh.paint_uniform_color([0.30, 0.33, 0.37])

    geometries: list[Any] = [plate_mesh]
    for point in geometry.active_coords_m:
        port = o3d.geometry.TriangleMesh.create_cylinder(
            radius=0.00070, height=0.0040, resolution=16
        )
        port.translate(point + np.asarray([0.0, 0.0, 0.001]))
        port.paint_uniform_color([0.02, 0.02, 0.025])
        geometries.append(port)
    for point in geometry.dummy_coords_m:
        dimple = o3d.geometry.TriangleMesh.create_cylinder(
            radius=0.00075, height=0.0010, resolution=16
        )
        dimple.translate(point - np.asarray([0.0, 0.0, 0.0005]))
        dimple.paint_uniform_color([0.55, 0.58, 0.63])
        geometries.append(dimple)

    camera_recess = o3d.geometry.TriangleMesh.create_cylinder(
        radius=0.006, height=0.0045, resolution=48
    )
    camera_recess.translate(np.asarray([0.0, 0.0, 0.001]))
    camera_recess.paint_uniform_color([0.03, 0.07, 0.12])
    geometries.append(camera_recess)
    return geometries


if __name__ == "__main__":
    array = build_spiral_geometry()
    output = Path(__file__).with_name("array_config.json")
    array.save_json(output)
    print(
        f"saved {output}: {len(array.active_coords_m)} active, "
        f"{len(array.dummy_coords_m)} dummy, "
        f"{array.max_active_aperture_m * 1000:.2f} mm aperture"
    )
