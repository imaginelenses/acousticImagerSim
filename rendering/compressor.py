"""FBX loader, PBR material dictionary, and ModernGL compressor renderer."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import struct
import zlib

import moderngl
import numpy as np
from PIL import Image

from imager.camera import PinholeCamera
from simulation.placement import CM_TO_METERS, CompressorPlacement
from simulation.pose import RigidPose

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "Compressor"
FBX_PATH = ASSETS_DIR / "Compressor.fbx"

MATERIAL_TEXTURES: dict[str, dict[str, str]] = {
    "777_01 - Default": {
        "base_color": "777_01 - Default_BaseColor.jpg",
        "normal": "777_01 - Default_Normal.jpg",
        "orm": "777_01 - Default_OcclusionRoughnessMetallic.jpg",
    },
    "777_20 - Default": {
        "base_color": "777_20 - Default_BaseColor.jpg",
        "normal": "777_20 - Default_Normal.jpg",
        "orm": "777_20 - Default_OcclusionRoughnessMetallic.jpg",
    },
    "777_Mat_plastik": {
        "base_color": "777_Mat_plastik_BaseColor.jpg",
        "normal": "777_Mat_plastik_Normal.jpg",
        "orm": "777_Mat_plastik_OcclusionRoughnessMetallic.jpg",
    },
    "777_Tsiferblat": {
        "base_color": "777_Tsiferblat_BaseColor.jpg",
        "normal": "777_Tsiferblat_Normal.jpg",
        "orm": "777_Tsiferblat_OcclusionRoughnessMetallic.jpg",
    },
}

_FBX_MATERIAL_TO_TEXTURE_KEY: dict[str, str] = {
    "Material #548": "777_01 - Default",
    "Material #549": "777_Mat_plastik",
    "Material #550": "777_20 - Default",
    "Material #622": "777_Tsiferblat",
}

# Material roughness/metallic overrides for untextured FBX materials.
_UNTEXTURED_PBR_OVERRIDES: dict[str, tuple[float, float]] = {
    "Hrom": (0.18, 0.95),         # chrome pump cylinder & fittings
    "03 - Default": (0.26, 0.90), # brass tubing & valves
    "08 - Default": (0.28, 0.05), # glossy red regulator cap
    "09 - Default": (0.45, 0.25), # dark metal / air hose
    "13 - Default": (0.08, 0.05), # semi-transparent gauge glass
    "19 - Default": (0.45, 0.05), # yellow accent
    "20 - Defau6lt": (0.45, 0.05),# yellow breather cap
    "20 - Default": (0.40, 0.20), # dark frame parts
    "01 - Default": (0.35, 0.05), # red paint
    "Mat_plastik": (0.60, 0.02),  # matte plastic
}


@dataclass(frozen=True)
class MaterialBatch:
    """Contiguous triangle batch sharing one FBX material."""

    name: str
    texture_key: str | None
    diffuse_rgb: tuple[float, float, float]
    roughness: float
    metallic: float
    opacity: float
    start_vertex: int
    vertex_count: int


@dataclass(frozen=True)
class CompressorMesh:
    """Interleaved vertex data (pos3, norm3, uv2, tangent4) and material batches."""

    vertices: np.ndarray  # (N, 12) float32
    batches: tuple[MaterialBatch, ...]
    bounds_min: np.ndarray
    bounds_max: np.ndarray


def _read_fbx_node(data: bytes, pos: int, version: int) -> tuple[tuple | None, int]:
    """Read one node from a binary FBX stream."""
    if version >= 7500:
        end_offset, num_props, prop_len, name_len = struct.unpack_from("<QQQB", data, pos)
        pos += 25
    else:
        end_offset, num_props, prop_len, name_len = struct.unpack_from("<IIIB", data, pos)
        pos += 13
    if end_offset == 0:
        return None, pos
    name = data[pos:pos + name_len].decode("latin1")
    pos += name_len
    props: list[object] = []
    prop_end = pos + prop_len
    for _ in range(num_props):
        tc = chr(data[pos])
        pos += 1
        if tc == "Y":
            props.append(struct.unpack_from("<h", data, pos)[0]); pos += 2
        elif tc == "C":
            props.append(bool(data[pos])); pos += 1
        elif tc == "I":
            props.append(struct.unpack_from("<i", data, pos)[0]); pos += 4
        elif tc == "F":
            props.append(struct.unpack_from("<f", data, pos)[0]); pos += 4
        elif tc == "D":
            props.append(struct.unpack_from("<d", data, pos)[0]); pos += 8
        elif tc == "L":
            props.append(struct.unpack_from("<q", data, pos)[0]); pos += 8
        elif tc in ("S", "R"):
            length = struct.unpack_from("<I", data, pos)[0]; pos += 4
            raw = data[pos:pos + length]; pos += length
            props.append(raw.decode("latin1") if tc == "S" else raw)
        elif tc in ("f", "d", "l", "i", "b"):
            arr_len, enc, comp_len = struct.unpack_from("<III", data, pos); pos += 12
            raw = data[pos:pos + comp_len]; pos += comp_len
            if enc == 1:
                raw = zlib.decompress(raw)
            dtype = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "|u1"}[tc]
            props.append(np.frombuffer(raw, dtype=dtype, count=arr_len))
        else:
            raise ValueError(f"Unsupported FBX property type {tc!r}")
    pos = prop_end
    children = []
    while pos < end_offset:
        child, pos = _read_fbx_node(data, pos, version)
        if child is None:
            break
        children.append(child)
    return (name, props, children), end_offset


def _parse_fbx(path: Path) -> dict[str, tuple]:
    """Parse top-level nodes from a binary FBX file."""
    data = path.read_bytes()
    if not data.startswith(b"Kaydara FBX Binary"):
        raise ValueError(f"{path} is not a binary FBX file")
    version = struct.unpack_from("<I", data, 23)[0]
    pos = 27
    nodes: dict[str, tuple] = {}
    while pos < len(data):
        node, pos = _read_fbx_node(data, pos, version)
        if node is None:
            break
        nodes[node[0]] = node
    return nodes


def _triangulate_polygons(
    pvi: np.ndarray, mat_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate FBX PolygonVertexIndex and return (tri_vert_idx, tri_pv_idx, tri_mat_idx)."""
    # Fast vectorized path when the mesh is already all triangles (true for Compressor.fbx)
    if pvi.size % 3 == 0:
        grouped = pvi.reshape(-1, 3)
        if np.all(grouped[:, :2] >= 0) and np.all(grouped[:, 2] < 0):
            tri_v = grouped.copy()
            tri_v[:, 2] = -tri_v[:, 2] - 1
            tri_pv = np.arange(pvi.size, dtype=np.int32).reshape(-1, 3)
            return tri_v.astype(np.int32), tri_pv, mat_indices.astype(np.int32)

    tri_v: list[tuple[int, int, int]] = []
    tri_pv: list[tuple[int, int, int]] = []
    tri_m: list[int] = []
    poly_start = 0
    poly_id = 0
    for pv_idx, raw_vi in enumerate(pvi):
        if raw_vi < 0:
            poly_end = pv_idx
            count = poly_end - poly_start + 1
            verts = [(-int(pvi[k]) - 1 if pvi[k] < 0 else int(pvi[k]))
                     for k in range(poly_start, poly_end + 1)]
            m = int(mat_indices[poly_id])
            for k in range(1, count - 1):
                tri_v.append((verts[0], verts[k], verts[k + 1]))
                tri_pv.append((poly_start, poly_start + k, poly_start + k + 1))
                tri_m.append(m)
            poly_start = pv_idx + 1
            poly_id += 1
    return (
        np.asarray(tri_v, dtype=np.int32),
        np.asarray(tri_pv, dtype=np.int32),
        np.asarray(tri_m, dtype=np.int32),
    )


def _compute_tangents(
    pos: np.ndarray, norm: np.ndarray, uv: np.ndarray
) -> np.ndarray:
    """Compute per-vertex vec4 tangents (xyz, handedness) from triangles (N*3, ...)."""
    p = pos.reshape(-1, 3, 3)
    n = norm.reshape(-1, 3, 3)
    t = uv.reshape(-1, 3, 2)

    dp1 = p[:, 1] - p[:, 0]
    dp2 = p[:, 2] - p[:, 0]
    duv1 = t[:, 1] - t[:, 0]
    duv2 = t[:, 2] - t[:, 0]
    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]

    valid = np.abs(det) > 1e-12
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    tan_face = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * inv_det[:, None]
    bit_face = (dp2 * duv1[:, 0:1] - dp1 * duv2[:, 0:1]) * inv_det[:, None]

    # Fallback tangent where UV area is degenerate
    fallback = np.where(np.abs(n[:, 0, 0:1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    tan_face[~valid] = np.cross(n[~valid, 0], fallback[~valid])
    bit_face[~valid] = np.cross(n[~valid, 0], tan_face[~valid])

    tan_v = np.repeat(tan_face[:, None, :], 3, axis=1).reshape(-1, 3)
    bit_v = np.repeat(bit_face[:, None, :], 3, axis=1).reshape(-1, 3)
    n_flat = norm.reshape(-1, 3)

    # Gram-Schmidt orthogonalization
    tan_ortho = tan_v - n_flat * np.sum(n_flat * tan_v, axis=1, keepdims=True)
    norms = np.linalg.norm(tan_ortho, axis=1, keepdims=True)
    # Handle collinear tangent/normal safely
    bad = norms[:, 0] < 1e-8
    if np.any(bad):
        fb = np.where(np.abs(n_flat[bad, 0:1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        tan_ortho[bad] = np.cross(n_flat[bad], fb)
        norms[bad] = np.linalg.norm(tan_ortho[bad], axis=1, keepdims=True)
    tan_ortho = tan_ortho / np.maximum(norms, 1e-8)

    handedness = np.where(
        np.sum(np.cross(n_flat, tan_ortho) * bit_v, axis=1) < 0.0, -1.0, 1.0
    ).astype(np.float32)
    return np.column_stack((tan_ortho.astype(np.float32), handedness))


def _resolve_fbx_materials(
    top: dict[str, tuple]
) -> tuple[list[str], dict[str, dict[str, object]], dict[str, str]]:
    """Extract ordered material names, properties, and connected texture prefixes."""
    objects = top["Objects"][2]
    connections = top["Connections"][2]

    model_materials: list[str] = [
        c[1][1].split("\x00")[0]
        for c in connections
        if c[1][0] == "OO"
        and c[1][2] == "Compressor\x00\x01Model"
        and "\x00\x01Material" in c[1][1]
    ]

    texture_files: dict[str, str] = {}
    for node in objects:
        if node[0] == "Texture":
            tname = node[1][0].split("\x00")[0]
            for child in node[2]:
                if child[0] == "RelativeFilename":
                    texture_files[tname] = str(child[1][0])

    mat_to_tex_key: dict[str, str] = dict(_FBX_MATERIAL_TO_TEXTURE_KEY)
    for conn in connections:
        c = conn[1]
        if c[0] == "OP" and "\x00\x01Texture" in c[1] and "\x00\x01Material" in c[2]:
            tex_name = c[1].split("\x00")[0]
            mat_name = c[2].split("\x00")[0]
            filename = texture_files.get(tex_name, "")
            for prefix in MATERIAL_TEXTURES:
                if filename.startswith(prefix):
                    mat_to_tex_key[mat_name] = prefix
                    break

    mat_props: dict[str, dict[str, object]] = {}
    for node in objects:
        if node[0] == "Material":
            mname = node[1][0].split("\x00")[0]
            props: dict[str, object] = {
                "diffuse": (0.5, 0.5, 0.5),
                "opacity": 1.0,
                "specular": 0.5,
                "shininess": 8.0,
            }
            for child in node[2]:
                if child[0] == "Properties60":
                    for p in child[2]:
                        pname = p[1][0]
                        if pname == "DiffuseColor":
                            props["diffuse"] = tuple(float(v) for v in p[1][3:6])
                        elif pname == "Opacity":
                            props["opacity"] = float(p[1][3])
                        elif pname == "SpecularFactor":
                            props["specular"] = float(p[1][3])
                        elif pname == "Shininess":
                            props["shininess"] = float(p[1][3])
            mat_props[mname] = props

    return model_materials, mat_props, mat_to_tex_key


@lru_cache(maxsize=4)
def load_compressor_mesh(
    fbx_path: Path = FBX_PATH,
    bottom_center_m: tuple[float, float, float] = (0.0, -2.0, 0.90),
) -> CompressorMesh:
    """Load and scale Compressor.fbx into room meters, grouped by material."""
    top = _parse_fbx(fbx_path)
    mat_names, mat_props, mat_to_tex_key = _resolve_fbx_materials(top)

    model = next(c for c in top["Objects"][2] if c[0] == "Model")
    raw_verts = np.asarray(
        next(mc[1] for mc in model[2] if mc[0] == "Vertices"), dtype=np.float64
    ).reshape(-1, 3)

    # Read FBX PreRotation and Lcl Translation (matching 3ds Max -> Y-up cm)
    pre_rot = np.array([-90.0, 0.0, 0.0])
    lcl_trans = np.zeros(3)
    for mc in model[2]:
        if mc[0] == "Properties60":
            for p in mc[2]:
                if p[1][0] == "PreRotation":
                    pre_rot = np.asarray(p[1][3:6], dtype=np.float64)
                elif p[1][0] == "Lcl Translation":
                    lcl_trans = np.asarray(p[1][3:6], dtype=np.float64)

    # Apply PreRotation (-90 deg around X) + Lcl Translation in asset cm frame.
    if np.allclose(pre_rot, [-90.0, 0.0, 0.0], atol=1e-3):
        verts_cm = np.column_stack((raw_verts[:, 0], raw_verts[:, 2], -raw_verts[:, 1])) + lcl_trans
    else:
        verts_cm = raw_verts + lcl_trans

    pvi = np.asarray(
        next(mc[1] for mc in model[2] if mc[0] == "PolygonVertexIndex"), dtype=np.int32
    )
    norm_layer = next(mc for mc in model[2] if mc[0] == "LayerElementNormal")
    raw_norms = np.asarray(
        next(mc[1] for mc in norm_layer[2] if mc[0] == "Normals"), dtype=np.float64
    ).reshape(-1, 3)
    if np.allclose(pre_rot, [-90.0, 0.0, 0.0], atol=1e-3):
        norms_cm = np.column_stack((raw_norms[:, 0], raw_norms[:, 2], -raw_norms[:, 1]))
    else:
        norms_cm = raw_norms

    uv_layer = next(mc for mc in model[2] if mc[0] == "LayerElementUV")
    uv_table = np.asarray(
        next(mc[1] for mc in uv_layer[2] if mc[0] == "UV"), dtype=np.float32
    ).reshape(-1, 2)
    uv_index = np.asarray(
        next(mc[1] for mc in uv_layer[2] if mc[0] == "UVIndex"), dtype=np.int32
    )

    mat_layer = next(mc for mc in model[2] if mc[0] == "LayerElementMaterial")
    poly_mats = np.asarray(
        next(mc[1] for mc in mat_layer[2] if mc[0] == "Materials"), dtype=np.int32
    )

    tri_v, tri_pv, tri_m = _triangulate_polygons(pvi, poly_mats)

    # Place mesh through the shared CompressorPlacement (scale cm->m, axis swap, floor pose);
    # swap triangle vertices (1, 2) because the axis swap reverses handedness.
    tank_mask = (tri_m == mat_names.index("Material #548")) if "Material #548" in mat_names else np.ones(len(tri_m), dtype=bool)
    tank_pts_cm = verts_cm[tri_v[tank_mask].ravel()]
    placement = CompressorPlacement.from_model_bounds(
        body_z_bounds_cm=(float(tank_pts_cm[:, 2].min()), float(tank_pts_cm[:, 2].max())),
        y_min_cm=float(verts_cm[:, 1].min()),
        depth_x_bounds_cm=(float(verts_cm[:, 0].min()), float(verts_cm[:, 0].max())),
        bottom_center_m=bottom_center_m,
    )
    verts_room = placement.transform_points(verts_cm)
    norms_room = placement.transform_directions(norms_cm)

    tri_v = tri_v[:, [0, 2, 1]]
    tri_pv = tri_pv[:, [0, 2, 1]]

    # Sort triangles by material so each material renders in one draw call;
    # keep transparent glass ("13 - Default") last.
    order = np.argsort(tri_m, kind="stable")
    tri_v = tri_v[order]
    tri_pv = tri_pv[order]
    tri_m = tri_m[order]

    pos_flat = verts_room[tri_v.ravel()].astype(np.float32)
    norm_flat = norms_room[tri_pv.ravel()].astype(np.float32)
    n_len = np.linalg.norm(norm_flat, axis=1, keepdims=True)
    norm_flat = norm_flat / np.maximum(n_len, 1e-8)
    uv_flat = uv_table[uv_index[tri_pv.ravel()]].astype(np.float32)
    tan_flat = _compute_tangents(pos_flat, norm_flat, uv_flat)

    interleaved = np.hstack((pos_flat, norm_flat, uv_flat, tan_flat)).astype(np.float32)

    batches: list[MaterialBatch] = []
    unique_mats, start_polys, poly_counts = np.unique(
        tri_m, return_index=True, return_counts=True
    )
    for m_idx, p_start, p_cnt in zip(unique_mats, start_polys, poly_counts):
        name = mat_names[int(m_idx)]
        props = mat_props.get(name, {})
        diffuse = tuple(float(c) for c in props.get("diffuse", (0.5, 0.5, 0.5)))  # type: ignore[arg-type]
        opacity = float(props.get("opacity", 1.0))  # type: ignore[arg-type]
        if name in _UNTEXTURED_PBR_OVERRIDES:
            roughness, metallic = _UNTEXTURED_PBR_OVERRIDES[name]
        else:
            shininess = float(props.get("shininess", 8.0))  # type: ignore[arg-type]
            roughness = float(np.clip(np.sqrt(2.0 / (shininess + 2.0)), 0.15, 0.85))
            metallic = 0.0
        batches.append(
            MaterialBatch(
                name=name,
                texture_key=mat_to_tex_key.get(name),
                diffuse_rgb=diffuse,
                roughness=roughness,
                metallic=metallic,
                opacity=opacity,
                start_vertex=int(p_start) * 3,
                vertex_count=int(p_cnt) * 3,
            )
        )

    # Sort batches so opaque materials draw before semi-transparent glass
    batches.sort(key=lambda b: (b.opacity < 0.99, b.start_vertex))

    return CompressorMesh(
        vertices=interleaved,
        batches=tuple(batches),
        bounds_min=verts_room.min(axis=0),
        bounds_max=verts_room.max(axis=0),
    )


_FLOOR_VERTEX_SHADER = """
#version 330
in vec3 in_position;
uniform mat4 u_view_proj;
out vec3 v_world_pos;
void main() {
    gl_Position = u_view_proj * vec4(in_position, 1.0);
    v_world_pos = in_position;
}
"""

_FLOOR_FRAGMENT_SHADER = """
#version 330
in vec3 v_world_pos;
uniform vec3 u_cam_pos;
uniform vec4 u_comp_footprint;  // (min_x, min_z, max_x, max_z)
out vec4 frag_color;

const float PI = 3.14159265359;

float checkers_grad_box(vec2 p) {
    vec2 w = fwidth(p) + 0.001;
    vec2 i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5)
                  - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}

void main() {
    // 0.5 m per MuJoCo checker square (2 squares per meter)
    vec2 tile_uv = v_world_pos.xz * 2.0;
    float chk = checkers_grad_box(tile_uv);
    // Classic MuJoCo slate-blue checker palette (in linear space)
    vec3 col1 = pow(vec3(0.20, 0.30, 0.40), vec3(2.2));
    vec3 col2 = pow(vec3(0.10, 0.15, 0.20), vec3(2.2));
    vec3 albedo = mix(col2, col1, chk);

    // Subtle soft contact shadow under the compressor body on the floor
    vec2 center = 0.5 * (u_comp_footprint.xy + u_comp_footprint.zw);
    vec2 half_ext = max(0.5 * (u_comp_footprint.zw - u_comp_footprint.xy), vec2(0.1));
    // Focus shadow under the main tank/wheels rather than the thin trailing hose
    vec2 body_center = vec2(center.x - 0.28, center.y);
    vec2 body_half = vec2(0.58, half_ext.y * 1.15);
    vec2 d = max(abs(v_world_pos.xz - body_center) - body_half, vec2(0.0));
    float dist = length(d);
    float shadow = mix(0.42, 1.0, smoothstep(0.0, 0.40, dist));

    vec3 N = vec3(0.0, 1.0, 0.0);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L1 = normalize(vec3(-1.2, 2.0, -2.0));
    vec3 L2 = normalize(vec3(1.8, 1.0, -1.6));
    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    vec3 H1 = normalize(V + L1);
    float spec1 = pow(max(dot(N, H1), 0.0), 32.0) * 0.08;

    vec3 lighting = vec3(0.28, 0.30, 0.35)
                  + vec3(2.2, 2.15, 2.10) * (diff1 / PI)
                  + vec3(1.0, 1.05, 1.12) * (diff2 / PI);
    vec3 color = (albedo * lighting + vec3(spec1)) * shadow;
    color = color / (color + vec3(1.0));
    color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
    frag_color = vec4(color, 1.0);
}
"""

_LINE_VERTEX_SHADER = """
#version 330
in vec3 in_position;
in vec3 in_color;
uniform mat4 u_view_proj;
out vec3 v_color;
void main() {
    gl_Position = u_view_proj * vec4(in_position, 1.0);
    v_color = in_color;
}
"""

_LINE_FRAGMENT_SHADER = """
#version 330
in vec3 v_color;
out vec4 frag_color;
void main() {
    frag_color = vec4(v_color, 1.0);
}
"""

_MESH_VERTEX_SHADER = """
#version 330
in vec3 in_position;
in vec3 in_normal;
in vec2 in_uv;
in vec4 in_tangent;

uniform mat4 u_view_proj;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_tangent;

void main() {
    gl_Position = u_view_proj * vec4(in_position, 1.0);
    v_world_pos = in_position;
    v_normal = in_normal;
    v_uv = in_uv;
    v_tangent = in_tangent;
}
"""

_MESH_FRAGMENT_SHADER = """
#version 330
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_tangent;

uniform vec3 u_cam_pos;
uniform int u_has_textures;
uniform int u_flip_normal_g;
uniform vec3 u_base_color;
uniform float u_roughness;
uniform float u_metallic;
uniform float u_opacity;

uniform sampler2D u_base_map;
uniform sampler2D u_normal_map;
uniform sampler2D u_orm_map;

out vec4 frag_color;

const float PI = 3.14159265359;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometry_schlick_ggx(max(dot(N, V), 0.0), roughness)
         * geometry_schlick_ggx(max(dot(N, L), 0.0), roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 eval_light(vec3 L_dir, vec3 radiance, vec3 N, vec3 V, vec3 albedo, float roughness, float metallic, vec3 F0) {
    vec3 L = normalize(L_dir);
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NDF = distribution_ggx(N, H, roughness);
    float G = geometry_smith(N, V, L, roughness);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);
    vec3 numerator = NDF * G * F;
    float denom = max(4.0 * max(dot(N, V), 0.0) * NdotL, 1e-4);
    vec3 specular = numerator / denom;
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 albedo;
    float ao = 1.0;
    float roughness = u_roughness;
    float metallic = u_metallic;

    if (u_has_textures != 0) {
        vec3 base_srgb = texture(u_base_map, v_uv).rgb;
        albedo = srgb_to_linear(base_srgb);

        vec3 orm = texture(u_orm_map, v_uv).rgb;
        ao = orm.r;
        roughness = clamp(orm.g, 0.05, 1.0);
        metallic = clamp(orm.b, 0.0, 1.0);

        vec3 tn = texture(u_normal_map, v_uv).xyz * 2.0 - 1.0;
        if (u_flip_normal_g != 0) {
            tn.y = -tn.y;
        }
        vec3 T = normalize(v_tangent.xyz - N * dot(N, v_tangent.xyz));
        vec3 B = v_tangent.w * cross(N, T);
        N = normalize(T * tn.x + B * tn.y + N * tn.z);
    } else {
        albedo = srgb_to_linear(u_base_color);
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    vec3 Lo = vec3(0.0);
    // Key light (upper-front-left toward compressor), fill light, and rim light
    Lo += eval_light(vec3(-1.2, 2.0, -2.0), vec3(2.2, 2.15, 2.10), N, V, albedo, roughness, metallic, F0);
    Lo += eval_light(vec3(1.8, 1.0, -1.6),  vec3(1.0, 1.05, 1.12), N, V, albedo, roughness, metallic, F0);
    Lo += eval_light(vec3(0.2, 1.8, 1.8),   vec3(0.9, 0.95, 1.00), N, V, albedo, roughness, metallic, F0);

    // Hemisphere ambient + subtle specular environment bounce for metallic surfaces
    float hemi = 0.5 + 0.5 * N.y;
    vec3 env_diffuse = mix(vec3(0.08, 0.09, 0.12), vec3(0.26, 0.28, 0.32), hemi);
    vec3 R = reflect(-V, N);
    float refl_hemi = 0.5 + 0.5 * R.y;
    vec3 env_spec = mix(vec3(0.08, 0.10, 0.13), vec3(0.55, 0.60, 0.68), refl_hemi);
    vec3 F_env = fresnel_schlick(max(dot(N, V), 0.0), F0);
    vec3 kD_env = (vec3(1.0) - F_env) * (1.0 - metallic);
    vec3 ambient = (kD_env * env_diffuse * albedo + F_env * env_spec * (1.0 - 0.65 * roughness)) * ao;

    vec3 color = ambient + Lo;
    // ACES-like / Reinhard tone mapping + sRGB encoding
    color = color / (color + vec3(1.0));
    color = linear_to_srgb(color);
    frag_color = vec4(color, u_opacity);
}
"""


def _camera_view_proj(camera: PinholeCamera, pose: RigidPose) -> np.ndarray:
    """Build column-major GLSL 4x4 view-projection matrix matching PinholeCamera.project."""
    fx_ndc = 1.0 / np.tan(np.deg2rad(camera.fov_x_deg) / 2.0)
    fy_ndc = 1.0 / np.tan(camera.fov_y_rad / 2.0)
    near = float(camera.near_m)
    far = float(camera.far_m)
    a = (far + near) / (far - near)
    b = -2.0 * far * near / (far - near)

    # Projection maps local (+X right, +Y up, +Z forward) to GL clip space (+w = +z_local)
    proj = np.array([
        [fx_ndc, 0.0, 0.0, 0.0],
        [0.0, fy_ndc, 0.0, 0.0],
        [0.0, 0.0, a, b],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float32)

    # View maps world -> local: p_local = R^T @ (p_world - t)
    view = np.eye(4, dtype=np.float32)
    r_t = pose.rotation.T.astype(np.float32)
    view[:3, :3] = r_t
    view[:3, 3] = -(r_t @ pose.translation.astype(np.float32))
    return (proj @ view).T.copy()  # transpose for OpenGL column-major upload


class CompressorGLRenderer:
    """Offscreen ModernGL renderer for the MuJoCo floor, room wireframe, and PBR compressor."""

    def __init__(
        self,
        width: int,
        height: int,
        room_lines: list[tuple[np.ndarray, np.ndarray]],
        room_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (-2.5, -2.0, -1.5),
            (2.5, 2.0, 1.5),
        ),
        flip_normal_g: bool = False,
        texture_max_size: int = 1024,
    ) -> None:
        self.width = width
        self.height = height
        self.flip_normal_g = flip_normal_g
        self.ctx = moderngl.create_standalone_context()
        self.fbo = self.ctx.simple_framebuffer((width, height), components=4)

        self.floor_prog = self.ctx.program(
            vertex_shader=_FLOOR_VERTEX_SHADER,
            fragment_shader=_FLOOR_FRAGMENT_SHADER,
        )
        self.line_prog = self.ctx.program(
            vertex_shader=_LINE_VERTEX_SHADER,
            fragment_shader=_LINE_FRAGMENT_SHADER,
        )
        self.mesh_prog = self.ctx.program(
            vertex_shader=_MESH_VERTEX_SHADER,
            fragment_shader=_MESH_FRAGMENT_SHADER,
        )

        # Upload MuJoCo-style checkerboard floor quad at y = low[1]
        low, high = room_bounds
        floor_y = float(low[1])
        floor_verts = np.asarray([
            [low[0], floor_y, low[2]],
            [high[0], floor_y, low[2]],
            [high[0], floor_y, high[2]],
            [low[0], floor_y, low[2]],
            [high[0], floor_y, high[2]],
            [low[0], floor_y, high[2]],
        ], dtype=np.float32)
        self.floor_vbo = self.ctx.buffer(floor_verts.tobytes())
        self.floor_vao = self.ctx.vertex_array(
            self.floor_prog,
            [(self.floor_vbo, "3f", "in_position")],
        )

        # Upload room wireframe lines
        line_verts: list[list[float]] = []
        for start, end in room_lines:
            c = (63 / 255.0, 76 / 255.0, 91 / 255.0) if end[2] == start[2] else (48 / 255.0, 61 / 255.0, 75 / 255.0)
            line_verts.append([float(start[0]), float(start[1]), float(start[2]), *c])
            line_verts.append([float(end[0]), float(end[1]), float(end[2]), *c])
        line_arr = np.asarray(line_verts, dtype=np.float32)
        self.line_vbo = self.ctx.buffer(line_arr.tobytes())
        self.line_vao = self.ctx.vertex_array(
            self.line_prog,
            [(self.line_vbo, "3f 3f", "in_position", "in_color")],
        )
        self.line_vertex_count = len(line_arr)

        # Upload compressor mesh seated on the floor
        self.mesh = load_compressor_mesh(bottom_center_m=(0.0, floor_y, 0.90))
        self.floor_prog["u_comp_footprint"].value = (
            float(self.mesh.bounds_min[0]),
            float(self.mesh.bounds_min[2]),
            float(self.mesh.bounds_max[0]),
            float(self.mesh.bounds_max[2]),
        )
        self.mesh_vbo = self.ctx.buffer(self.mesh.vertices.tobytes())
        self.mesh_vao = self.ctx.vertex_array(
            self.mesh_prog,
            [(self.mesh_vbo, "3f 3f 2f 4f", "in_position", "in_normal", "in_uv", "in_tangent")],
        )

        # Fallback 1x1 RGBA textures so units 0..2 always hold complete textures
        self._dummy_textures = (
            self._make_solid_texture((255, 255, 255, 255)),
            self._make_solid_texture((128, 128, 255, 255)),
            self._make_solid_texture((255, 128, 0, 255)),
        )

        self.textures: dict[str, tuple[moderngl.Texture, moderngl.Texture, moderngl.Texture]] = {}
        for mat_key, paths in MATERIAL_TEXTURES.items():
            base_tex = self._load_texture(ASSETS_DIR / paths["base_color"], texture_max_size)
            norm_tex = self._load_texture(ASSETS_DIR / paths["normal"], texture_max_size)
            orm_tex = self._load_texture(ASSETS_DIR / paths["orm"], texture_max_size)
            self.textures[mat_key] = (base_tex, norm_tex, orm_tex)

        self.mesh_prog["u_base_map"].value = 0
        self.mesh_prog["u_normal_map"].value = 1
        self.mesh_prog["u_orm_map"].value = 2

    def _make_solid_texture(self, rgba: tuple[int, int, int, int]) -> moderngl.Texture:
        """Create a complete 1x1 RGBA texture for unbound/untextured draw calls."""
        tex = self.ctx.texture((1, 1), 4, bytes(rgba))
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tex

    def _load_texture(self, path: Path, max_size: int) -> moderngl.Texture:
        """Load an image via Pillow, flip vertically for OpenGL V=0 bottom, and upload."""
        with Image.open(path) as img:
            # Let libjpeg decode at reduced DCT scale when downsampling 4K maps
            img.draft("RGB", (max_size, max_size))
            rgba = img.convert("RGBA")
            if max(rgba.size) > max_size:
                rgba = rgba.resize((max_size, max_size), Image.Resampling.BILINEAR)
            flipped = rgba.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            tex = self.ctx.texture(flipped.size, 4, flipped.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = True
        tex.repeat_y = True
        return tex

    def render(self, camera: PinholeCamera, pose: RigidPose) -> np.ndarray:
        """Render the room wireframe and PBR compressor into a top-left-origin RGB array."""
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(15 / 255.0, 19 / 255.0, 27 / 255.0, 1.0, depth=1.0)
        view_proj = _camera_view_proj(camera, pose)

        self.ctx.disable(moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_mask = True
        self.floor_prog["u_view_proj"].write(view_proj.tobytes())
        self.floor_prog["u_cam_pos"].value = tuple(float(v) for v in pose.translation)
        self.floor_vao.render(moderngl.TRIANGLES, vertices=6)

        self.line_prog["u_view_proj"].write(view_proj.tobytes())
        self.line_vao.render(moderngl.LINES, vertices=self.line_vertex_count)

        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.front_face = "cw"
        self.mesh_prog["u_view_proj"].write(view_proj.tobytes())
        self.mesh_prog["u_cam_pos"].value = tuple(float(v) for v in pose.translation)
        self.mesh_prog["u_flip_normal_g"].value = 1 if self.flip_normal_g else 0

        for batch in self.mesh.batches:
            is_transparent = batch.opacity < 0.99
            if is_transparent:
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                self.ctx.depth_mask = False
            else:
                self.ctx.disable(moderngl.BLEND)
                self.ctx.depth_mask = True

            if batch.texture_key and batch.texture_key in self.textures:
                base_tex, norm_tex, orm_tex = self.textures[batch.texture_key]
                base_tex.use(0)
                norm_tex.use(1)
                orm_tex.use(2)
                self.mesh_prog["u_has_textures"].value = 1
            else:
                self._dummy_textures[0].use(0)
                self._dummy_textures[1].use(1)
                self._dummy_textures[2].use(2)
                self.mesh_prog["u_has_textures"].value = 0

            self.mesh_prog["u_base_color"].value = batch.diffuse_rgb
            self.mesh_prog["u_roughness"].value = batch.roughness
            self.mesh_prog["u_metallic"].value = batch.metallic
            self.mesh_prog["u_opacity"].value = batch.opacity
            self.mesh_vao.render(
                moderngl.TRIANGLES,
                vertices=batch.vertex_count,
                first=batch.start_vertex,
            )

        self.ctx.depth_mask = True
        self.ctx.disable(moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)

        raw = self.fbo.read(components=3, alignment=1)
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        return np.flipud(frame).copy()
