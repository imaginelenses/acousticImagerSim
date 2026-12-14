"""Deterministic device-frame microphone array geometry.

The array is a fixed logarithmic-spiral lattice of ``N_ARMS x NODES_PER_ARM``
nodes. ``occupancy_mask.json`` marks which nodes hold an active microphone
(1) and which are cosmetic dummy dimples (0); exactly 64 must be active.
There is no randomness: the same mask and parameters always give the same
geometry.

``NODE_SPACING_M`` is the physical unit of the lattice: the radial distance
between two consecutive nodes on an arm. It fixes the outer radius and the
shortest wavelength the array can sample without spatial aliasing.

Run ``python imager/array.py`` to plot the layout.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

OCCUPANCY_MASK_PATH = Path(__file__).with_name("occupancy_mask.json")
ACTIVE_COUNT = 64
SPEED_OF_SOUND_M_S = 343.0

NODE_SPACING_M = 0.0035        # radial distance between consecutive nodes on an arm
R_MIN_M = 0.010                # radius of the innermost node ring (camera keep-out)
SPIRAL_ANGLE_DEG = 45.0
FACEPLATE_MARGIN_M = 0.008     # clearance between the outermost node and the housing edge
FACEPLATE_CHAMFER_M = 0.010
MIN_ACTIVE_PITCH_M = 0.004


@dataclass(frozen=True)
class SpiralNode:
    """One generated spiral-lattice location and its active/dummy assignment."""

    arm: int
    index: int
    radius: float
    angle: float
    xyz: np.ndarray
    active: bool


@dataclass(frozen=True)
class MicArray:
    """Validated array coordinates, occupancy mask, and lattice metadata."""

    nodes: tuple[SpiralNode, ...]
    active_coords_m: np.ndarray
    dummy_coords_m: np.ndarray
    all_coords_m: np.ndarray
    occupancy: np.ndarray
    node_spacing_m: float
    r_min_m: float = R_MIN_M
    faceplate_margin_m: float = FACEPLATE_MARGIN_M
    faceplate_chamfer_m: float = FACEPLATE_CHAMFER_M

    @property
    def max_active_aperture_m(self) -> float:
        """Return the largest pairwise distance among active ports in XY."""

        points = self.active_coords_m[:, :2]
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        return float(distances.max())

    @property
    def min_active_pitch_m(self) -> float:
        """Return the closest separation between active microphones."""
        points = self.active_coords_m[:, :2]
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        return float(distances.min())

    @property
    def min_resolvable_wavelength_m(self) -> float:
        """Shortest wavelength sampled without aliasing: two node spacings."""
        return 2.0 * self.node_spacing_m

    @property
    def max_resolvable_frequency_hz(self) -> float:
        """Highest frequency matching ``min_resolvable_wavelength_m`` in air."""
        return SPEED_OF_SOUND_M_S / self.min_resolvable_wavelength_m

    @property
    def faceplate_outline_xy(self) -> np.ndarray:
        """Chamfered rectangle that encloses every node plus the margin."""
        return faceplate_outline(self.all_coords_m, self.faceplate_margin_m,
                                 self.faceplate_chamfer_m)


def load_occupancy_mask(path: str | Path = OCCUPANCY_MASK_PATH) -> np.ndarray:
    """Read the JSON occupancy mask and check it is binary with 64 active nodes."""

    with open(path, encoding="utf-8") as handle:
        mask = np.asarray(json.load(handle)["occupancy_mask"])
    if mask.ndim != 2:
        raise ValueError(f"occupancy_mask must be 2D (n_arms, pts_per_arm), got shape {mask.shape}")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("occupancy_mask must contain only 0 and 1 values")
    if int(mask.sum()) != ACTIVE_COUNT:
        raise ValueError(f"occupancy_mask must have {ACTIVE_COUNT} active entries, got {int(mask.sum())}")
    return mask.astype(np.int8)


def faceplate_outline(coords_m: np.ndarray, margin_m: float = FACEPLATE_MARGIN_M,
                      chamfer_m: float = FACEPLATE_CHAMFER_M) -> np.ndarray:
    """Clockwise chamfered rectangle containing all nodes, viewed from +Z.

    The chamfer is reduced when needed so no node is cut off at a corner.
    """

    xy = np.abs(coords_m[:, :2])
    half_w = float(xy[:, 0].max()) + margin_m
    half_h = float(xy[:, 1].max()) + margin_m
    slack = half_w + half_h - float((xy[:, 0] + xy[:, 1]).max()) - margin_m
    c = max(0.0, min(chamfer_m, slack))
    return np.asarray([
        [-half_w + c, -half_h], [half_w - c, -half_h], [half_w, -half_h + c],
        [half_w, half_h - c], [half_w - c, half_h], [-half_w + c, half_h],
        [-half_w, half_h - c], [-half_w, -half_h + c],
    ])


def build_spiral_mic_array(
    occupancy_mask: np.ndarray | None = None,
    node_spacing_m: float = NODE_SPACING_M,
    r_min_m: float = R_MIN_M,
    spiral_angle_deg: float = SPIRAL_ANGLE_DEG,
    ccw: bool = True,
    theta_offset_deg: float = 0.0,
    z_m: float = 0.0,
) -> MicArray:
    """Build the fixed spiral lattice; nodes on an arm are ``node_spacing_m`` apart radially."""

    mask = load_occupancy_mask() if occupancy_mask is None else np.asarray(occupancy_mask)
    if mask.ndim != 2:
        raise ValueError(f"occupancy_mask must be 2D (n_arms, pts_per_arm), got shape {mask.shape}")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("occupancy_mask must contain only 0 and 1 values")
    if int(mask.sum()) != ACTIVE_COUNT:
        raise ValueError(f"occupancy_mask must have {ACTIVE_COUNT} active entries, got {int(mask.sum())}")
    if r_min_m <= 0 or node_spacing_m <= 0:
        raise ValueError("r_min_m and node_spacing_m must be positive")

    n_arms, pts_per_arm = mask.shape
    radii = r_min_m + node_spacing_m * np.arange(pts_per_arm, dtype=np.float64)
    direction = 1.0 if ccw else -1.0
    theta_arm = direction * np.tan(np.deg2rad(spiral_angle_deg)) * np.log(radii / r_min_m)
    arm_angles = np.linspace(0.0, 2.0 * np.pi, n_arms, endpoint=False) + np.deg2rad(theta_offset_deg)

    nodes = []
    for arm in range(n_arms):
        for idx in range(pts_per_arm):
            r = float(radii[idx])
            angle = float((arm_angles[arm] + theta_arm[idx]) % (2.0 * np.pi))
            xyz = np.array([r * np.cos(angle), r * np.sin(angle), float(z_m)])
            nodes.append(SpiralNode(arm, idx, r, angle, xyz, bool(mask[arm, idx])))

    all_coords = np.vstack([node.xyz for node in nodes])
    occupancy = np.asarray([node.active for node in nodes])
    result = MicArray(
        nodes=tuple(nodes),
        active_coords_m=all_coords[occupancy],
        dummy_coords_m=all_coords[~occupancy],
        all_coords_m=all_coords,
        occupancy=occupancy,
        node_spacing_m=float(node_spacing_m),
        r_min_m=float(r_min_m),
    )
    _validate_geometry(result)
    return result


build_spiral_array = build_spiral_mic_array


def _validate_geometry(geometry: MicArray) -> None:
    """Enforce the mechanical constraints before geometry reaches downstream use."""

    if geometry.active_coords_m.shape != (ACTIVE_COUNT, 3):
        raise AssertionError(f"Expected {ACTIVE_COUNT} active ports, got {geometry.active_coords_m.shape[0]}")
    radii = np.linalg.norm(geometry.all_coords_m[:, :2], axis=1)
    if np.any(radii < geometry.r_min_m - 1e-12):
        raise AssertionError("A lattice node overlaps the central camera keep-out")
    outline = geometry.faceplate_outline_xy
    half_w, half_h = outline[:, 0].max(), outline[:, 1].max()
    c = half_w - outline[1, 0]
    x, y = np.abs(geometry.all_coords_m[:, 0]), np.abs(geometry.all_coords_m[:, 1])
    if not np.all((x <= half_w) & (y <= half_h) & (x + y <= half_w + half_h - c)):
        raise AssertionError("A lattice node lies outside the faceplate rectangle")
    if geometry.min_active_pitch_m < MIN_ACTIVE_PITCH_M - 1e-12:
        raise AssertionError("Active microphone pitch is below 4 mm")


def visualize_mic_array(
    mic_array: MicArray,
    *,
    show_arms: bool = True,
    label_arms: bool = True,
    label_indices: bool = False,
    ax=None,
):
    """Plot active/dummy mic positions and the faceplate outline in millimetres."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure

    arms: dict[int, list[SpiralNode]] = {}
    for node in mic_array.nodes:
        arms.setdefault(node.arm, []).append(node)

    outline_mm = mic_array.faceplate_outline_xy * 1e3
    closed = np.vstack([outline_mm, outline_mm[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color="#555555", linewidth=1.5, zorder=1)

    if show_arms:
        for arm_nodes in arms.values():
            arm_nodes.sort(key=lambda n: n.index)
            pts_mm = np.array([n.xyz[:2] for n in arm_nodes]) * 1e3
            ax.plot(pts_mm[:, 0], pts_mm[:, 1], color="#d0d0d0", linewidth=0.8, zorder=1)

    if mic_array.dummy_coords_m.size > 0:
        dummy_mm = mic_array.dummy_coords_m[:, :2] * 1e3
        ax.scatter(dummy_mm[:, 0], dummy_mm[:, 1], s=85, facecolors="white",
                   edgecolors="#666666", linewidths=1.1,
                   label=f"Dummy ({len(dummy_mm)})", zorder=2)
    active_mm = mic_array.active_coords_m[:, :2] * 1e3
    ax.scatter(active_mm[:, 0], active_mm[:, 1], s=85, facecolors="#222222",
               edgecolors="#222222", linewidths=1.1,
               label=f"Active ({len(active_mm)})", zorder=3)

    max_r_mm = max(n.radius for n in mic_array.nodes) * 1e3
    ax.add_patch(plt.Circle((0.0, 0.0), max_r_mm * 0.08, color="#222222", zorder=4))
    ax.add_patch(plt.Circle((0.0, 0.0), mic_array.r_min_m * 1e3 * 0.8, fill=False,
                            edgecolor="#888888", linewidth=1.2, zorder=4))

    if label_arms:
        for arm_id, arm_nodes in arms.items():
            outer = max(arm_nodes, key=lambda n: n.index)
            r_label = outer.radius * 1e3 * 1.10
            ax.text(r_label * np.cos(outer.angle), r_label * np.sin(outer.angle), f"A{arm_id}",
                    ha="center", va="center", fontsize=8, color="#444444", fontweight="bold")

    if label_indices:
        for node in mic_array.nodes:
            x_mm, y_mm = node.xyz[:2] * 1e3
            ax.text(x_mm, y_mm, str(node.index), ha="center", va="center", fontsize=5.5,
                    color="white" if node.active else "#444444", zorder=5)

    limit = float(np.abs(outline_mm).max()) * 1.08
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"Spiral Mic Array — {len(mic_array.active_coords_m)} / {len(mic_array.all_coords_m)} active\n"
        f"node spacing {mic_array.node_spacing_m * 1e3:.2f} mm → "
        f"λ_min {mic_array.min_resolvable_wavelength_m * 1e3:.1f} mm "
        f"({mic_array.max_resolvable_frequency_hz / 1e3:.1f} kHz)"
    )
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig, ax


def main() -> None:
    """Build the default array and show its layout."""
    import matplotlib.pyplot as plt

    array = build_spiral_mic_array()
    visualize_mic_array(array, label_arms=True, label_indices=True)
    plt.show()


if __name__ == "__main__":
    main()
