#!/usr/bin/env python3
"""High-definition GPU-accelerated offline 3D renderer for Callis maps.

Supports two rendering styles on VTK 9 offscreen OpenGL:
  - ``solid`` (default): 100% real map voxels with 3D Sky-View Ambient Occlusion
    + directional sun relief + lit spherical splats (``dark`` or ``light`` theme).
  - ``holo``: Holographic / EPIC-style additive-emissive Gaussian splatting on pure
    black background with glowing bead trajectory trail and subtle laser bloom.

Strictly renders actual map points only: no hole filling, no interpolation,
and Unknown points remain visible in the canonical Callis palette.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter
import vtk
from vtk.util import numpy_support

import render_common as rc


THEMES = {
    "dark": {
        "bg_bottom": (13 / 255.0, 19 / 255.0, 28 / 255.0),
        "bg_top": (25 / 255.0, 36 / 255.0, 52 / 255.0),
        "grid_rgb": (130 / 255.0, 158 / 255.0, 192 / 255.0),
        "grid_opacity": 0.10,
        "traj_rgb": (224 / 255.0, 244 / 255.0, 255 / 255.0),
        "traj_secondary": (56 / 255.0, 189 / 255.0, 248 / 255.0),
        "traj_opacity": 0.86,
        "truth_rgb": (250 / 255.0, 204 / 255.0, 21 / 255.0),
        "start_rgb": (52 / 255.0, 211 / 255.0, 153 / 255.0),
        "end_rgb": (248 / 255.0, 113 / 255.0, 113 / 255.0),
        "panel_bg": (14, 20, 30, 216),
        "panel_border": (71, 85, 105, 135),
        "title_fg": (244, 248, 252, 255),
        "sub_fg": (176, 194, 216, 255),
        "muted_fg": (136, 156, 178, 255),
    },
    "light": {
        "bg_bottom": (236 / 255.0, 241 / 255.0, 247 / 255.0),
        "bg_top": (252 / 255.0, 253 / 255.0, 255 / 255.0),
        "grid_rgb": (100 / 255.0, 116 / 255.0, 139 / 255.0),
        "grid_opacity": 0.14,
        "traj_rgb": (3 / 255.0, 105 / 255.0, 161 / 255.0),
        "traj_secondary": (30 / 255.0, 64 / 255.0, 175 / 255.0),
        "traj_opacity": 0.84,
        "truth_rgb": (217 / 255.0, 119 / 255.0, 6 / 255.0),
        "start_rgb": (16 / 255.0, 185 / 255.0, 129 / 255.0),
        "end_rgb": (220 / 255.0, 38 / 255.0, 38 / 255.0),
        "panel_bg": (255, 255, 255, 232),
        "panel_border": (203, 213, 225, 210),
        "title_fg": (15, 23, 42, 255),
        "sub_fg": (71, 85, 105, 255),
        "muted_fg": (100, 116, 139, 255),
    },
    "holo": {
        "bg_bottom": (0.0, 0.0, 0.0),
        "bg_top": (0.0, 0.0, 0.0),
        "grid_rgb": (70 / 255.0, 90 / 255.0, 120 / 255.0),
        "grid_opacity": 0.0,
        "traj_rgb": (235 / 255.0, 248 / 255.0, 255 / 255.0),
        "traj_secondary": (80 / 255.0, 210 / 255.0, 255 / 255.0),
        "traj_opacity": 0.95,
        "truth_rgb": (255 / 255.0, 215 / 255.0, 64 / 255.0),
        "start_rgb": (74 / 255.0, 222 / 255.0, 128 / 255.0),
        "end_rgb": (251 / 255.0, 113 / 255.0, 133 / 255.0),
        "panel_bg": (5, 7, 12, 205),
        "panel_border": (55, 70, 92, 115),
        "title_fg": (245, 249, 255, 255),
        "sub_fg": (172, 190, 214, 255),
        "muted_fg": (132, 150, 174, 255),
    },
}

# EPIC / FUEL style warm-orange -> golden-yellow -> emerald-green -> cyan-blue -> violet
HOLO_Z_STOPS = np.array([0.00, 0.16, 0.36, 0.60, 0.82, 1.00], dtype=np.float32)
HOLO_Z_COLORS = np.array(
    [
        [245, 58, 18],    # warm laser orange-red (ground)
        [252, 138, 12],   # rich amber orange (curbs / base walls)
        [248, 216, 20],   # luminous golden yellow (lower facades)
        [18, 224, 92],    # vivid emerald green (upper walls / roofs / canopies)
        [16, 168, 248],   # electric cyan-blue (tall roofs)
        [130, 58, 245],   # deep neon violet (tower peak)
    ],
    dtype=np.float32,
)

FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
]
FONT_CANDIDATES_REG = [
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
]
FONT_CANDIDATES_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
]


def _load_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--semantic-npz", type=Path, help="Semantic fusion NPZ")
    parser.add_argument("--semantic-ply", type=Path, help="Semantic fusion ASCII PLY")
    parser.add_argument("--geometry-ply", type=Path, help="Geometry ASCII PLY")
    parser.add_argument("--geometry-npz", type=Path, help="Geometry NPZ with xyz")
    parser.add_argument("--classes", type=Path, default=None, help="semantic_classes_v1.json")
    parser.add_argument("--config", type=Path, default=rc.DEFAULT_CONFIG)
    parser.add_argument("--trajectory-csv", type=Path, action="append", default=[])
    parser.add_argument("--trajectory-label", action="append", default=[])
    parser.add_argument("--truth-csv", type=Path, action="append", default=[])
    parser.add_argument("--truth-label", action="append", default=[])
    parser.add_argument(
        "--views",
        nargs="+",
        choices=("oblique", "hero", "closeup", "topdown"),
        default=["oblique", "hero", "closeup", "topdown"],
        help="Camera views to render",
    )
    parser.add_argument("--style", choices=("solid", "holo"), default="solid", help="Rendering aesthetic")
    parser.add_argument("--theme", choices=("dark", "light"), default="dark", help="Theme for solid style")
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1500)
    parser.add_argument("--point-radius", type=float, default=0.105, help="World splat radius (m) for overview views")
    parser.add_argument("--closeup-radius", type=float, default=0.074, help="World splat radius (m) for closeup view")
    parser.add_argument("--topdown-radius", type=float, default=0.115, help="World splat radius (m) for topdown view")
    parser.add_argument("--holo-gain", type=float, default=0.036, help="Additive per-voxel energy scale for holo style")
    parser.add_argument("--holo-radius", type=float, default=0.056, help="Gaussian splat radius (m) for holo style")
    parser.add_argument("--holo-z-max", type=float, default=None, help="Upper Z clamp (m) for holo geometry rainbow")
    parser.add_argument("--bead-spacing", type=float, default=5.5, help="Arc-length spacing (m) for glowing trajectory beads in holo style")
    parser.add_argument("--tube-radius", type=float, default=0.17, help="3D trajectory tube radius (m)")
    parser.add_argument("--elev", type=float, default=None, help="Override oblique elevation (deg)")
    parser.add_argument("--azim", type=float, default=None, help="Override oblique azimuth (deg)")
    parser.add_argument("--focus-center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Explicit focus point for closeup view")
    parser.add_argument("--camera-manifest", type=Path, default=None, help="Lock exact camera poses from an existing render_manifest_*.json")
    parser.add_argument("--z-range", type=float, nargs=2, default=None, metavar=("ZMIN", "ZMAX"), help="Explicit elevation color bounds (m) for geometry mode")
    parser.add_argument("--sample", type=int, default=0, help="Optional point limit (0 = render ALL points)")
    parser.add_argument("--edl", action="store_true", help="Additionally enable screen-space VTK EDL shading pass (solid style)")
    parser.add_argument("--no-ao", action="store_true", help="Disable 3D Sky-View AO + directional relief shading (solid style)")
    parser.add_argument("--no-grid", action="store_true", help="Disable subtle ground reference grid")
    parser.add_argument("--no-trajectory", action="store_true", help="Hide trajectory on all views")
    parser.add_argument("--trajectory-on-closeup", action="store_true", help="Also draw trajectory on closeup & hero views")
    parser.add_argument("--title", default="", help="Override figure title")
    parser.add_argument("--subtitle", default="", help="Optional subtitle line")
    parser.add_argument("--compare-baseline", type=Path, default=None, help="Optional baseline PNG to place side-by-side with oblique")
    parser.add_argument("--baseline-label", default="Previous: Matplotlib (120k sampled)", help="Left caption for side-by-side comparison")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def _turbo_rgb(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    cmap = rc.plt.get_cmap("turbo")
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgba = cmap(t)
    return np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)


def _holo_rainbow_rgb(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Warm orange -> gold -> emerald -> cyan -> violet ramp matching EPIC/FUEL."""
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0).astype(np.float32)
    r = np.interp(t, HOLO_Z_STOPS, HOLO_Z_COLORS[:, 0])
    g = np.interp(t, HOLO_Z_STOPS, HOLO_Z_COLORS[:, 1])
    b = np.interp(t, HOLO_Z_STOPS, HOLO_Z_COLORS[:, 2])
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def _semantic_rgb(context: Mapping, labels: np.ndarray, theme_name: str, style: str) -> np.ndarray:
    palette = context["palette"]
    lut = np.zeros((256, 3), dtype=np.uint8)
    fallback = rc.hex_to_rgb(palette.get(0, "#64748B"))
    lut[:] = fallback
    for cid, hex_color in palette.items():
        if 0 <= int(cid) <= 255:
            lut[int(cid)] = rc.hex_to_rgb(hex_color)
    rgb = lut[labels.astype(np.uint8)].copy()
    if style == "solid" and theme_name == "light":
        other_mask = labels == 8
        if np.any(other_mask):
            rgb[other_mask] = np.array([148, 163, 184], dtype=np.uint8)
    return rgb


def _prepare_holo_energy_rgb(
    base_rgb: np.ndarray,
    labels: np.ndarray | None,
    gain: float,
) -> np.ndarray:
    """Scale RGB into additive holographic energy budget without losing hue saturation."""
    arr = base_rgb.astype(np.float32) / 255.0
    # Boost chromatic purity slightly so additive overlap glows vividly instead of turning chalky white
    mean_c = arr.mean(axis=1, keepdims=True)
    arr = np.clip(mean_c + (arr - mean_c) * 1.28, 0.0, 1.0)
    # Gamma lift keeps distinct hues vivid across additive overlap levels
    arr = np.power(arr, 1.15) * float(gain)

    if labels is not None:
        # Keep Unknown visible as subtle slate-blue wireframe haze without overpowering labeled structures
        unknown = labels == 0
        if np.any(unknown):
            arr[unknown] *= 0.36
        # Balance bright dense building walls vs compact semantic classes
        bldg = labels == 2
        if np.any(bldg):
            arr[bldg] *= 0.78
        vehicle = labels == 7
        if np.any(vehicle):
            arr[vehicle] *= 1.55
        veg = labels == 3
        if np.any(veg):
            arr[veg] *= 1.20
        road = labels == 1
        if np.any(road):
            arr[road] *= 1.25
        sidewalk = labels == 5
        if np.any(sidewalk):
            arr[sidewalk] *= 1.10
        other = labels == 8
        if np.any(other):
            arr[other] *= 0.72

    # Ensure every real voxel emits at least a faint photon so no point disappears
    scaled = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    non_black = base_rgb.max(axis=1) > 0
    too_dim = non_black & (scaled.max(axis=1) < 2)
    if np.any(too_dim):
        dom = base_rgb[too_dim].astype(np.float32)
        dom = dom / np.maximum(dom.max(axis=1, keepdims=True), 1.0) * 2.0
        scaled[too_dim] = np.clip(np.round(dom), 0, 255).astype(np.uint8)
    return scaled


def _apply_3d_sky_ao_shading(
    xyz: np.ndarray,
    base_rgb: np.ndarray,
    theme_name: str,
) -> np.ndarray:
    """Compute physically grounded 3D Sky-View AO & directional sun relief."""
    pts = xyz.astype(np.float32, copy=False)
    res = 0.35
    xy_min = pts[:, :2].min(axis=0)
    gx = np.floor((pts[:, 0] - xy_min[0]) / res).astype(np.int32)
    gy = np.floor((pts[:, 1] - xy_min[1]) / res).astype(np.int32)
    nx = int(gx.max()) + 3
    ny = int(gy.max()) + 3

    z_max = np.full((nx, ny), -1e6, dtype=np.float32)
    np.maximum.at(z_max, (gx + 1, gy + 1), pts[:, 2])
    valid = z_max > -1e5
    z_floor = float(np.percentile(pts[:, 2], 5.0))
    z_filled = np.where(valid, z_max, z_floor)

    z_near_env = maximum_filter(z_filled, size=5)
    z_wide_env = maximum_filter(z_filled, size=13)
    dh_near = np.clip(z_near_env[gx + 1, gy + 1] - pts[:, 2], 0.0, 10.0)
    dh_wide = np.clip(z_wide_env[gx + 1, gy + 1] - pts[:, 2], 0.0, 18.0)

    ao_near = 1.0 - 0.24 * (1.0 - np.exp(-dh_near / 2.2))
    ao_wide = 1.0 - 0.16 * (1.0 - np.exp(-dh_wide / 6.5))
    ao = ao_near * ao_wide

    z_smooth = gaussian_filter(z_filled, sigma=1.1)
    dz_dx, dz_dy = np.gradient(z_smooth, res)
    inv_len = 1.0 / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
    nx_g = -dz_dx * inv_len
    ny_g = -dz_dy * inv_len
    nz_g = inv_len
    sun = np.array([-0.52, -0.58, 0.63], dtype=np.float32)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(
        nx_g[gx + 1, gy + 1] * sun[0]
        + ny_g[gx + 1, gy + 1] * sun[1]
        + nz_g[gx + 1, gy + 1] * sun[2],
        0.0,
        1.0,
    )
    sun_factor = 0.80 + 0.30 * ndotl

    z_p5, z_p98 = np.percentile(pts[:, 2], [5.0, 98.0])
    z_norm = np.clip((pts[:, 2] - z_p5) / max(float(z_p98 - z_p5), 1.0), 0.0, 1.0)
    elev_lift = 0.94 + 0.16 * (z_norm ** 0.7)

    gain = ao * sun_factor * elev_lift
    if theme_name == "light":
        gain = np.clip(gain * 0.96, 0.48, 1.12)
    else:
        gain = np.clip(gain * 1.06, 0.52, 1.22)

    shaded = base_rgb.astype(np.float32) * gain[:, None]
    return np.clip(np.round(shaded), 0, 255).astype(np.uint8)


def _resample_polyline_arclength(track: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a 3D polyline at roughly uniform arc-length spacing for bead trails."""
    if len(track) <= 2:
        return track.copy()
    diffs = np.diff(track, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < spacing:
        return track[[0, -1]]
    n_pts = max(2, int(math.floor(total / spacing)) + 1)
    targets = np.linspace(0.0, total, n_pts)
    out = np.empty((n_pts, 3), dtype=np.float64)
    for axis in range(3):
        out[:, axis] = np.interp(targets, cum, track[:, axis])
    return out


def _build_solid_pointcloud_actor(
    xyz: np.ndarray,
    rgb: np.ndarray,
    radius: float,
) -> vtk.vtkActor:
    pts_f32 = np.ascontiguousarray(xyz, dtype=np.float32)
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)

    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(pts_f32, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_pts)

    vtk_colors = numpy_support.numpy_to_vtk(rgb_u8, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_colors.SetNumberOfComponents(3)
    vtk_colors.SetName("Colors")
    poly.GetPointData().SetScalars(vtk_colors)

    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(poly)
    mapper.SetScaleFactor(float(radius))
    mapper.SetEmissive(False)
    mapper.SetTriangleScale(1.15)
    mapper.SetScalarVisibility(True)
    mapper.SetColorModeToDirectScalars()
    mapper.SetSplatShaderCode(
        "//VTK::Color::Impl\n"
        "float dist2 = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);\n"
        "if (dist2 > 1.0) { discard; }\n"
        "float z = sqrt(max(0.0, 1.0 - dist2));\n"
        "float bead = 0.84 + 0.16 * z;\n"
        "ambientColor *= bead;\n"
        "diffuseColor *= bead;\n"
        "opacity = 1.0;\n"
    )

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetAmbient(0.76)
    prop.SetDiffuse(0.32)
    prop.SetSpecular(0.04)
    prop.SetSpecularPower(14.0)
    return actor


def _build_holo_pointcloud_actor(
    xyz: np.ndarray,
    energy_rgb: np.ndarray,
    radius: float,
) -> vtk.vtkActor:
    """Build additive-emissive Gaussian splat actor for X-ray/holographic laser glow."""
    pts_f32 = np.ascontiguousarray(xyz, dtype=np.float32)
    rgb_u8 = np.ascontiguousarray(energy_rgb, dtype=np.uint8)

    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(pts_f32, deep=True))

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_pts)

    vtk_colors = numpy_support.numpy_to_vtk(rgb_u8, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_colors.SetNumberOfComponents(3)
    vtk_colors.SetName("Colors")
    poly.GetPointData().SetScalars(vtk_colors)

    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(poly)
    mapper.SetEmissive(True)  # Native VTK additive Gaussian blending!
    mapper.SetScaleFactor(float(radius))
    mapper.SetTriangleScale(1.65)
    mapper.SetScalarVisibility(True)
    mapper.SetColorModeToDirectScalars()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(1.0)
    return actor


def _build_holo_bead_trajectory_actors(
    track: np.ndarray,
    bead_spacing: float,
    bead_radius: float,
    start_rgb: tuple[float, float, float],
    end_rgb: tuple[float, float, float],
) -> list[vtk.vtkActor]:
    """Build EPIC-style delicate glowing white/cyan waypoint beads + hair-thin thread."""
    if len(track) < 2:
        return []
    beads = _resample_polyline_arclength(track, spacing=bead_spacing)
    actors: list[vtk.vtkActor] = []

    # 1. Crisp white pearl beads via vtkGlyph3D (never blows out into bright blobs)
    pts_f32 = np.ascontiguousarray(beads, dtype=np.float32)
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(pts_f32, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_pts)

    bead_sph = vtk.vtkSphereSource()
    bead_sph.SetRadius(float(bead_radius))
    bead_sph.SetThetaResolution(12)
    bead_sph.SetPhiResolution(12)

    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(bead_sph.GetOutputPort())
    glyph.SetInputData(poly)
    glyph.ScalingOff()
    glyph.Update()

    g_mapper = vtk.vtkPolyDataMapper()
    g_mapper.SetInputConnection(glyph.GetOutputPort())
    g_actor = vtk.vtkActor()
    g_actor.SetMapper(g_mapper)
    g_actor.GetProperty().SetColor(0.88, 0.96, 1.0)
    g_actor.GetProperty().SetAmbient(0.85)
    g_actor.GetProperty().SetDiffuse(0.25)
    actors.append(g_actor)

    # 2. Very subtle cyan-blue soft aura around each bead
    aura_rgb = np.tile(np.array([18, 52, 85], dtype=np.uint8), (len(beads), 1))
    vtk_c = numpy_support.numpy_to_vtk(aura_rgb, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_c.SetNumberOfComponents(3)
    poly_a = vtk.vtkPolyData()
    poly_a.SetPoints(vtk_pts)
    poly_a.GetPointData().SetScalars(vtk_c)
    m_aura = vtk.vtkPointGaussianMapper()
    m_aura.SetInputData(poly_a)
    m_aura.SetEmissive(True)
    m_aura.SetScaleFactor(float(bead_radius * 1.9))
    m_aura.SetTriangleScale(1.8)
    m_aura.SetScalarVisibility(True)
    m_aura.SetColorModeToDirectScalars()
    a_aura = vtk.vtkActor()
    a_aura.SetMapper(m_aura)
    a_aura.GetProperty().SetOpacity(1.0)
    actors.append(a_aura)

    # 3. Hair-thin translucent-look dim cyan connecting filament
    pts_line = np.ascontiguousarray(track, dtype=np.float32)
    vtk_pts_l = vtk.vtkPoints()
    vtk_pts_l.SetData(numpy_support.numpy_to_vtk(pts_line, deep=True))
    polyline = vtk.vtkPolyLine()
    polyline.GetPointIds().SetNumberOfIds(len(track))
    for i in range(len(track)):
        polyline.GetPointIds().SetId(i, i)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polyline)
    poly_l = vtk.vtkPolyData()
    poly_l.SetPoints(vtk_pts_l)
    poly_l.SetLines(cells)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(poly_l)
    tube.SetRadius(float(bead_radius * 0.22))
    tube.SetNumberOfSides(8)
    tube.Update()
    m_line = vtk.vtkPolyDataMapper()
    m_line.SetInputConnection(tube.GetOutputPort())
    a_line = vtk.vtkActor()
    a_line.SetMapper(m_line)
    a_line.GetProperty().SetColor(0.18, 0.50, 0.80)
    a_line.GetProperty().SetAmbient(0.95)
    a_line.GetProperty().SetDiffuse(0.05)
    actors.append(a_line)

    # 4. Start / End accent beacons
    for pt, color in ((track[0], start_rgb), (track[-1], end_rgb)):
        sph = vtk.vtkSphereSource()
        sph.SetCenter(float(pt[0]), float(pt[1]), float(pt[2]))
        sph.SetRadius(float(bead_radius * 2.2))
        sph.SetThetaResolution(18)
        sph.SetPhiResolution(18)
        sm = vtk.vtkPolyDataMapper()
        sm.SetInputConnection(sph.GetOutputPort())
        sa = vtk.vtkActor()
        sa.SetMapper(sm)
        sa.GetProperty().SetColor(*color)
        sa.GetProperty().SetAmbient(0.90)
        sa.GetProperty().SetDiffuse(0.20)
        actors.append(sa)

    return actors


def _build_trajectory_actors(
    track: np.ndarray,
    rgb: tuple[float, float, float],
    tube_radius: float,
    opacity: float,
    start_rgb: tuple[float, float, float],
    end_rgb: tuple[float, float, float],
    add_endpoints: bool = True,
) -> list[vtk.vtkActor]:
    if len(track) < 2:
        return []
    pts_f32 = np.ascontiguousarray(track, dtype=np.float32)
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_support.numpy_to_vtk(pts_f32, deep=True))

    polyline = vtk.vtkPolyLine()
    polyline.GetPointIds().SetNumberOfIds(len(track))
    for i in range(len(track)):
        polyline.GetPointIds().SetId(i, i)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polyline)

    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk_pts)
    poly.SetLines(cells)

    tube = vtk.vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetRadius(float(tube_radius))
    tube.SetNumberOfSides(14)
    tube.CappingOn()
    tube.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*rgb)
    prop.SetOpacity(float(opacity))
    prop.SetAmbient(0.55)
    prop.SetDiffuse(0.55)
    prop.SetSpecular(0.30)
    prop.SetSpecularPower(24.0)

    actors = [actor]
    if add_endpoints:
        for point, color in ((track[0], start_rgb), (track[-1], end_rgb)):
            sphere = vtk.vtkSphereSource()
            sphere.SetCenter(float(point[0]), float(point[1]), float(point[2]))
            sphere.SetRadius(float(tube_radius * 4.2))
            sphere.SetThetaResolution(20)
            sphere.SetPhiResolution(20)
            s_mapper = vtk.vtkPolyDataMapper()
            s_mapper.SetInputConnection(sphere.GetOutputPort())
            s_actor = vtk.vtkActor()
            s_actor.SetMapper(s_mapper)
            s_prop = s_actor.GetProperty()
            s_prop.SetColor(*color)
            s_prop.SetAmbient(0.6)
            s_prop.SetDiffuse(0.5)
            s_prop.SetSpecular(0.35)
            actors.append(s_actor)
    return actors


def _build_ground_grid_actor(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_plane: float,
    step: float,
    rgb: tuple[float, float, float],
    opacity: float,
) -> vtk.vtkActor:
    gx0 = math.floor(x_min / step) * step - step
    gx1 = math.ceil(x_max / step) * step + step
    gy0 = math.floor(y_min / step) * step - step
    gy1 = math.ceil(y_max / step) * step + step

    pts = vtk.vtkPoints()
    lines = vtk.vtkCellArray()
    idx = 0
    for x in np.arange(gx0, gx1 + 0.5 * step, step):
        pts.InsertNextPoint(float(x), float(gy0), float(z_plane))
        pts.InsertNextPoint(float(x), float(gy1), float(z_plane))
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, idx)
        line.GetPointIds().SetId(1, idx + 1)
        lines.InsertNextCell(line)
        idx += 2
    for y in np.arange(gy0, gy1 + 0.5 * step, step):
        pts.InsertNextPoint(float(gx0), float(y), float(z_plane))
        pts.InsertNextPoint(float(gx1), float(y), float(z_plane))
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, idx)
        line.GetPointIds().SetId(1, idx + 1)
        lines.InsertNextCell(line)
        idx += 2

    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(lines)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*rgb)
    prop.SetOpacity(float(opacity))
    prop.SetLineWidth(1.0)
    return actor


def _setup_lighting(renderer: vtk.vtkRenderer) -> None:
    renderer.AutomaticLightCreationOff()
    renderer.RemoveAllLights()

    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    key.SetPosition(-180.0, -220.0, 280.0)
    key.SetFocalPoint(30.0, 0.0, 5.0)
    key.SetColor(1.0, 0.99, 0.96)
    key.SetIntensity(0.85)
    renderer.AddLight(key)

    fill = vtk.vtkLight()
    fill.SetLightTypeToSceneLight()
    fill.SetPosition(240.0, 180.0, 160.0)
    fill.SetFocalPoint(30.0, 0.0, 5.0)
    fill.SetColor(0.88, 0.93, 1.0)
    fill.SetIntensity(0.45)
    renderer.AddLight(fill)

    head = vtk.vtkLight()
    head.SetLightTypeToHeadlight()
    head.SetColor(1.0, 1.0, 1.0)
    head.SetIntensity(0.28)
    renderer.AddLight(head)


def _auto_closeup_center(xyz: np.ndarray, labels: np.ndarray | None) -> np.ndarray:
    p15 = np.percentile(xyz[:, :2], 15, axis=0)
    p85 = np.percentile(xyz[:, :2], 85, axis=0)
    best_score = -1.0
    best_xy = np.median(xyz[:, :2], axis=0)
    for cx in np.linspace(p15[0], p85[0], 8):
        for cy in np.linspace(p15[1], p85[1], 8):
            mask = (np.abs(xyz[:, 0] - cx) <= 24.0) & (np.abs(xyz[:, 1] - cy) <= 24.0)
            n = int(mask.sum())
            if n < 8000:
                continue
            z_span = float(np.percentile(xyz[mask, 2], 95) - np.percentile(xyz[mask, 2], 10))
            if labels is None:
                score = float(n) * (z_span + 1.0)
            else:
                sub = labels[mask]
                known_frac = float(np.mean(sub != 0))
                has_bldg = float(np.mean(sub == 2))
                has_road = float(np.mean(sub == 1))
                has_veg = float(np.mean(sub == 3))
                has_veh = float(np.mean(sub == 7))
                diversity = (
                    min(has_bldg, 0.42) * 2.2
                    + min(has_road, 0.25) * 2.5
                    + min(has_veg, 0.20) * 2.0
                    + min(has_veh, 0.05) * 7.0
                )
                score = known_frac * diversity * math.log10(n + 10.0) * (0.6 + 0.04 * min(z_span, 20.0))
            if score > best_score:
                best_score = score
                best_xy = np.array([cx, cy], dtype=np.float64)
    in_block = (np.abs(xyz[:, 0] - best_xy[0]) <= 24.0) & (np.abs(xyz[:, 1] - best_xy[1]) <= 24.0)
    cz = float(np.percentile(xyz[in_block, 2], 50)) if np.any(in_block) else 3.5
    return np.array([best_xy[0], best_xy[1], max(cz, 3.0)], dtype=np.float64)


def _configure_camera(
    renderer: vtk.vtkRenderer,
    view: str,
    xyz: np.ndarray,
    labels: np.ndarray | None,
    width: int,
    height: int,
    elev_override: float | None = None,
    azim_override: float | None = None,
    focus_override: Sequence[float] | None = None,
    locked_cam: Mapping | None = None,
) -> dict:
    cam = renderer.GetActiveCamera()
    if locked_cam is not None:
        if locked_cam.get("projection") == "orthographic":
            cam.ParallelProjectionOn()
            fp = locked_cam["focal_point"]
            cam.SetFocalPoint(float(fp[0]), float(fp[1]), float(fp[2]))
            cam.SetPosition(float(fp[0]), float(fp[1]), float(fp[2]) + 400.0)
            cam.SetViewUp(0.0, 1.0, 0.0)
            cam.SetParallelScale(float(locked_cam["parallel_scale"]))
        else:
            cam.ParallelProjectionOff()
            fp = locked_cam["focal_point"]
            pos = locked_cam["camera_position"]
            cam.SetViewAngle(float(locked_cam.get("fov_deg", 30.0)))
            cam.SetFocalPoint(float(fp[0]), float(fp[1]), float(fp[2]))
            cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
            cam.SetViewUp(0.0, 0.0, 1.0)
        renderer.ResetCameraClippingRange()
        return dict(locked_cam)
    x_lo, x_hi = np.percentile(xyz[:, 0], [1.5, 98.5])
    y_lo, y_hi = np.percentile(xyz[:, 1], [1.5, 98.5])
    z_lo, z_hi = np.percentile(xyz[:, 2], [2.0, 98.5])
    cx = 0.5 * (x_lo + x_hi)
    cy = 0.5 * (y_lo + y_hi)
    cz = 0.5 * (z_lo + z_hi)
    dx = max(float(x_hi - x_lo), 10.0)
    dy = max(float(y_hi - y_lo), 10.0)
    aspect = float(width) / max(float(height), 1.0)

    if view == "topdown":
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(cx, cy, cz)
        cam.SetPosition(cx, cy, z_hi + max(dx, dy) * 2.0)
        cam.SetViewUp(0.0, 1.0, 0.0)
        half_h_from_y = 0.5 * dy * 1.28
        half_h_from_x = (0.5 * dx * 1.14) / aspect
        parallel_scale = max(half_h_from_y, half_h_from_x)
        cam.SetParallelScale(parallel_scale)
        renderer.ResetCameraClippingRange()
        return {
            "view": view,
            "projection": "orthographic",
            "focal_point": [float(cx), float(cy), float(cz)],
            "parallel_scale": float(parallel_scale),
        }

    cam.ParallelProjectionOff()
    if view == "closeup":
        focus = (
            np.asarray(focus_override, dtype=np.float64)
            if focus_override is not None
            else _auto_closeup_center(xyz, labels)
        )
        elev_deg = 25.0
        azim_deg = -44.0
        fov_deg = 32.0
        distance = 86.0
    elif view == "hero":
        focus = np.array([cx + 0.04 * dx, cy - 0.02 * dy, cz * 0.60], dtype=np.float64)
        elev_deg = 22.0
        azim_deg = -38.0
        fov_deg = 30.0
        radius_xy = 0.5 * math.hypot(dx, dy)
        distance = radius_xy / math.tan(math.radians(fov_deg * 0.5)) * 0.68
    else:
        focus = np.array([cx, cy, cz * 0.55], dtype=np.float64)
        elev_deg = 28.0 if elev_override is None else float(elev_override)
        azim_deg = -58.0 if azim_override is None else float(azim_override)
        fov_deg = 30.0
        radius_xy = 0.5 * math.hypot(dx, dy)
        distance = radius_xy / math.tan(math.radians(fov_deg * 0.5)) * 0.76

    elev = math.radians(elev_deg)
    azim = math.radians(azim_deg)
    pos = np.array(
        [
            focus[0] + distance * math.cos(elev) * math.cos(azim),
            focus[1] + distance * math.cos(elev) * math.sin(azim),
            focus[2] + distance * math.sin(elev),
        ],
        dtype=np.float64,
    )
    cam.SetViewAngle(fov_deg)
    cam.SetFocalPoint(float(focus[0]), float(focus[1]), float(focus[2]))
    cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
    cam.SetViewUp(0.0, 0.0, 1.0)
    renderer.ResetCameraClippingRange()
    return {
        "view": view,
        "projection": "perspective",
        "elev_deg": float(elev_deg),
        "azim_deg": float(azim_deg),
        "fov_deg": float(fov_deg),
        "distance_m": float(distance),
        "focal_point": [float(v) for v in focus],
        "camera_position": [float(v) for v in pos],
    }


def _apply_holo_bloom(img_rgba: Image.Image) -> Image.Image:
    """Apply subtle, restrained laser glow preserving crisp edges and pure black void."""
    base = img_rgba.convert("RGB")
    glow_tight = base.filter(ImageFilter.GaussianBlur(radius=2.2))
    glow_wide = base.filter(ImageFilter.GaussianBlur(radius=8.0))
    a_base = np.asarray(base, dtype=np.float32)
    a_t = np.asarray(glow_tight, dtype=np.float32)
    a_w = np.asarray(glow_wide, dtype=np.float32)
    comp = a_base + 0.14 * a_t + 0.06 * a_w
    # Smooth highlight shoulder without lifting pure black background
    comp = 255.0 * (comp / (comp + 38.0)) * (293.0 / 255.0)
    # Keep true black void crisp
    comp = np.where(a_base.max(axis=2, keepdims=True) < 1.5, comp * 0.65, comp)
    out = Image.fromarray(np.clip(np.round(comp), 0, 255).astype(np.uint8), mode="RGB")
    return out.convert("RGBA")


class _OffscreenVTKSession:
    """Reuses a single offscreen GLX vtkRenderWindow across views in one process."""

    def __init__(self, width: int, height: int):
        self.width = int(width)
        self.height = int(height)
        self.renderer = vtk.vtkRenderer()
        self.rw = vtk.vtkRenderWindow()
        self.rw.SetOffScreenRendering(1)
        self.rw.SetSize(self.width, self.height)
        self.rw.SetMultiSamples(4)
        self.rw.AddRenderer(self.renderer)

    def render_view(
        self,
        *,
        xyz: np.ndarray,
        rgb: np.ndarray,
        labels: np.ndarray | None,
        estimated_tracks: Sequence[tuple[str, np.ndarray]],
        truth_tracks: Sequence[tuple[str, np.ndarray]],
        view: str,
        style: str,
        theme_name: str,
        point_radius: float,
        tube_radius: float,
        bead_spacing: float,
        use_edl: bool,
        show_grid: bool,
        elev_override: float | None = None,
        azim_override: float | None = None,
        focus_override: Sequence[float] | None = None,
        locked_cam: Mapping | None = None,
    ) -> tuple[Image.Image, dict]:
        ren = self.renderer
        ren.RemoveAllViewProps()
        ren.SetPass(None)

        effective_theme = "holo" if style == "holo" else theme_name
        theme = THEMES[effective_theme]
        if style == "holo":
            ren.GradientBackgroundOff()
            ren.SetBackground(*theme["bg_bottom"])
        else:
            ren.GradientBackgroundOn()
            ren.SetBackground(*theme["bg_bottom"])
            ren.SetBackground2(*theme["bg_top"])
        ren.UseFXAAOn()
        _setup_lighting(ren)

        if style == "solid" and show_grid and view != "topdown":
            x_lo, x_hi = np.percentile(xyz[:, 0], [1.5, 98.5])
            y_lo, y_hi = np.percentile(xyz[:, 1], [1.5, 98.5])
            z_ground = float(np.percentile(xyz[:, 2], 4.0)) - 0.15
            ren.AddActor(
                _build_ground_grid_actor(
                    x_lo, x_hi, y_lo, y_hi, z_ground,
                    step=20.0,
                    rgb=theme["grid_rgb"],
                    opacity=theme["grid_opacity"],
                )
            )

        if style == "holo":
            ren.AddActor(_build_holo_pointcloud_actor(xyz, rgb, radius=point_radius))
            bead_r = 0.24 if view != "closeup" else 0.16
            for _, track in estimated_tracks:
                for actor in _build_holo_bead_trajectory_actors(
                    track,
                    bead_spacing=bead_spacing,
                    bead_radius=bead_r,
                    start_rgb=theme["start_rgb"],
                    end_rgb=theme["end_rgb"],
                ):
                    ren.AddActor(actor)
        else:
            ren.AddActor(_build_solid_pointcloud_actor(xyz, rgb, radius=point_radius))
            eff_tube = tube_radius * (0.75 if view == "closeup" else 1.0)
            for idx, (_, track) in enumerate(estimated_tracks):
                color = theme["traj_rgb"] if idx == 0 else theme["traj_secondary"]
                for actor in _build_trajectory_actors(
                    track,
                    color,
                    eff_tube,
                    theme["traj_opacity"],
                    theme["start_rgb"],
                    theme["end_rgb"],
                    add_endpoints=(idx == 0),
                ):
                    ren.AddActor(actor)
            for _, track in truth_tracks:
                for actor in _build_trajectory_actors(
                    track,
                    theme["truth_rgb"],
                    eff_tube * 0.8,
                    0.85,
                    theme["start_rgb"],
                    theme["end_rgb"],
                    add_endpoints=False,
                ):
                    ren.AddActor(actor)

            if use_edl and view != "topdown":
                basic_passes = vtk.vtkRenderStepsPass()
                edl = vtk.vtkEDLShading()
                edl.SetDelegatePass(basic_passes)
                ren.SetPass(edl)

        cam_info = _configure_camera(
            ren,
            view=view,
            xyz=xyz,
            labels=labels,
            width=self.width,
            height=self.height,
            elev_override=elev_override,
            azim_override=azim_override,
            focus_override=focus_override,
            locked_cam=locked_cam,
        )

        self.rw.Render()

        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(self.rw)
        w2i.SetScale(1)
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.Modified()
        w2i.Update()

        vtk_img = w2i.GetOutput()
        dims = vtk_img.GetDimensions()
        arr = numpy_support.vtk_to_numpy(vtk_img.GetPointData().GetScalars())
        arr = arr.reshape((dims[1], dims[0], 3))
        arr = np.flipud(arr)
        img = Image.fromarray(arr, mode="RGB").convert("RGBA")
        if style == "holo":
            img = _apply_holo_bloom(img)
        return img, cam_info

    def close(self) -> None:
        self.rw.Finalize()


def _draw_hud(
    base_img: Image.Image,
    *,
    title: str,
    subtitle: str,
    footer: str,
    legend_items: Sequence[tuple[str, tuple[int, int, int], str]],
    theme_name: str,
    show_trajectory_legend: Sequence[tuple[str, tuple[int, int, int]]],
    z_range: tuple[float, float] | None = None,
    z_ramp_fn=None,
) -> Image.Image:
    theme = THEMES[theme_name]
    w, h = base_img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    scale = w / 2400.0
    pad = int(28 * scale)
    f_title = _load_font(FONT_CANDIDATES_BOLD, max(16, int(34 * scale)))
    f_sub = _load_font(FONT_CANDIDATES_REG, max(12, int(20 * scale)))
    f_leg = _load_font(FONT_CANDIDATES_REG, max(11, int(19 * scale)))
    f_leg_pct = _load_font(FONT_CANDIDATES_MONO, max(10, int(17 * scale)))
    f_foot = _load_font(FONT_CANDIDATES_MONO, max(10, int(16 * scale)))

    t_box = draw.textbbox((0, 0), title, font=f_title)
    s_box = draw.textbbox((0, 0), subtitle, font=f_sub) if subtitle else (0, 0, 0, 0)
    card_w = max(t_box[2] - t_box[0], s_box[2] - s_box[0]) + int(46 * scale)
    card_h = (t_box[3] - t_box[1]) + ((s_box[3] - s_box[1]) + int(12 * scale) if subtitle else 0) + int(34 * scale)
    r_card = int(14 * scale)
    draw.rounded_rectangle(
        [pad, pad, pad + card_w, pad + card_h],
        radius=r_card,
        fill=theme["panel_bg"],
        outline=theme["panel_border"],
        width=max(1, int(1.5 * scale)),
    )
    tx = pad + int(22 * scale)
    ty = pad + int(14 * scale)
    draw.text((tx, ty), title, font=f_title, fill=theme["title_fg"])
    if subtitle:
        draw.text((tx, ty + (t_box[3] - t_box[1]) + int(10 * scale)), subtitle, font=f_sub, fill=theme["sub_fg"])

    bar_h = int(78 * scale) if (legend_items or show_trajectory_legend or z_range) else int(46 * scale)
    bar_y0 = h - pad - bar_h
    bar_y1 = h - pad
    draw.rounded_rectangle(
        [pad, bar_y0, w - pad, bar_y1],
        radius=r_card,
        fill=theme["panel_bg"],
        outline=theme["panel_border"],
        width=max(1, int(1.5 * scale)),
    )

    cursor_x = pad + int(24 * scale)
    row_y = bar_y0 + int(15 * scale)
    sw = int(16 * scale)

    if z_range is not None:
        cb_w = int(280 * scale)
        cb_h = int(16 * scale)
        label_l = f"Z: {z_range[0]:.1f} m"
        label_r = f"{z_range[1]:.1f} m"
        draw.text((cursor_x, row_y - int(2 * scale)), label_l, font=f_leg, fill=theme["title_fg"])
        lb = draw.textbbox((0, 0), label_l, font=f_leg)
        cursor_x += (lb[2] - lb[0]) + int(12 * scale)
        ramp_fn = z_ramp_fn or _turbo_rgb
        ramp = ramp_fn(np.linspace(0.0, 1.0, cb_w), 0.0, 1.0)
        for i in range(cb_w):
            c = tuple(int(v) for v in ramp[i]) + (255,)
            draw.line([(cursor_x + i, row_y + int(2 * scale)), (cursor_x + i, row_y + int(2 * scale) + cb_h)], fill=c)
        draw.rectangle(
            [cursor_x, row_y + int(2 * scale), cursor_x + cb_w, row_y + int(2 * scale) + cb_h],
            outline=theme["panel_border"],
            width=1,
        )
        cursor_x += cb_w + int(12 * scale)
        draw.text((cursor_x, row_y - int(2 * scale)), label_r, font=f_leg, fill=theme["title_fg"])
        rb = draw.textbbox((0, 0), label_r, font=f_leg)
        cursor_x += (rb[2] - rb[0]) + int(30 * scale)

    for name, rgb, pct_text in legend_items:
        draw.rounded_rectangle(
            [cursor_x, row_y + int(2 * scale), cursor_x + sw, row_y + int(2 * scale) + sw],
            radius=int(4 * scale),
            fill=rgb + (255,),
            outline=(255, 255, 255, 70) if theme_name != "light" else (15, 23, 42, 60),
            width=1,
        )
        cursor_x += sw + int(8 * scale)
        draw.text((cursor_x, row_y - int(2 * scale)), name, font=f_leg, fill=theme["title_fg"])
        nb = draw.textbbox((0, 0), name, font=f_leg)
        cursor_x += (nb[2] - nb[0]) + int(6 * scale)
        if pct_text:
            draw.text((cursor_x, row_y), pct_text, font=f_leg_pct, fill=theme["muted_fg"])
            pb = draw.textbbox((0, 0), pct_text, font=f_leg_pct)
            cursor_x += (pb[2] - pb[0]) + int(22 * scale)
        else:
            cursor_x += int(18 * scale)

    for t_name, t_rgb in show_trajectory_legend:
        ly = row_y + int(10 * scale)
        if theme_name == "holo":
            for ox in (4, 14, 24):
                r_dot = max(2, int(3.2 * scale))
                cx_dot = cursor_x + int(ox * scale)
                draw.ellipse([cx_dot - r_dot, ly - r_dot, cx_dot + r_dot, ly + r_dot], fill=t_rgb + (255,))
        else:
            draw.line([(cursor_x, ly), (cursor_x + int(26 * scale), ly)], fill=t_rgb + (255,), width=max(2, int(4 * scale)))
        cursor_x += int(34 * scale)
        draw.text((cursor_x, row_y - int(2 * scale)), t_name, font=f_leg, fill=theme["title_fg"])
        tb = draw.textbbox((0, 0), t_name, font=f_leg)
        cursor_x += (tb[2] - tb[0]) + int(22 * scale)

    foot_y = bar_y1 - int(28 * scale)
    draw.text((pad + int(24 * scale), foot_y), footer, font=f_foot, fill=theme["muted_fg"])

    return Image.alpha_composite(base_img, overlay).convert("RGB")


def _make_comparison_panel(
    baseline_path: Path,
    hd_img: Image.Image,
    baseline_label: str,
    hd_label: str,
    output_path: Path,
    theme_name: str,
) -> Path:
    base_img = Image.open(baseline_path).convert("RGB")
    target_h = 1280
    bw = int(round(base_img.width * (target_h / base_img.height)))
    hw = int(round(hd_img.width * (target_h / hd_img.height)))
    resample = getattr(Image, "Resampling", Image).LANCZOS
    b_res = base_img.resize((bw, target_h), resample)
    h_res = hd_img.resize((hw, target_h), resample)

    gap = 24
    header_h = 74
    pad = 24
    canvas_w = pad * 2 + bw + gap + hw
    canvas_h = pad * 2 + header_h + target_h
    bg = (6, 8, 14) if theme_name == "holo" else ((11, 16, 24) if theme_name == "dark" else (241, 245, 249))
    accent = (56, 189, 248) if theme_name != "light" else (3, 105, 161)
    canvas = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(FONT_CANDIDATES_BOLD, 30)
    draw.text((pad + 6, pad + 18), baseline_label, font=f_hdr, fill=(176, 192, 212) if theme_name != "light" else (71, 85, 105))
    draw.text((pad + bw + gap + 6, pad + 18), hd_label, font=f_hdr, fill=accent)

    canvas.paste(b_res, (pad, pad + header_h))
    canvas.paste(h_res, (pad + bw + gap, pad + header_h))
    draw.rectangle([pad, pad + header_h, pad + bw, pad + header_h + target_h], outline=(71, 85, 105), width=2)
    draw.rectangle([pad + bw + gap, pad + header_h, pad + bw + gap + hw, pad + header_h + target_h], outline=accent, width=3)

    canvas.save(output_path, quality=95)
    return output_path


def main(argv=None) -> int:
    args = parse_args(argv)
    sources = [args.semantic_npz, args.semantic_ply, args.geometry_ply, args.geometry_npz]
    if sum(v is not None for v in sources) != 1:
        raise SystemExit("Provide exactly one of --semantic-npz, --semantic-ply, --geometry-ply, --geometry-npz")

    context = rc.load_context(args.config, args.classes)
    if args.semantic_npz or args.semantic_ply:
        source = args.semantic_npz or args.semantic_ply
        data = rc.read_semantic(source)
        mode = "semantic"
        stem = "semantic_holo" if args.style == "holo" else "semantic_hd"
        xyz = data["xyz"]
        labels = data["label"]
        ignore_id = int(context["ignore_id"])
        known_mask = (labels != 0) & (labels != ignore_id)
        unknown_mask = labels == 0
        default_title = "Callis 3D Semantic Map"
    else:
        source = args.geometry_ply or args.geometry_npz
        data = rc.read_geometry(source)
        mode = "geometry"
        stem = "geometry_holo" if args.style == "holo" else "geometry_hd"
        xyz = data["xyz"]
        labels = None
        known_mask = np.ones(len(xyz), dtype=bool)
        unknown_mask = np.zeros(len(xyz), dtype=bool)
        default_title = "Callis 3D Geometry Map"

    total_points = len(xyz)
    if args.sample and 0 < args.sample < total_points:
        idx = rc.sample_indices(total_points, args.sample, rc.seed_value(context))
        xyz_render = xyz[idx]
        labels_render = labels[idx] if labels is not None else None
    else:
        xyz_render = xyz
        labels_render = labels

    effective_theme = "holo" if args.style == "holo" else args.theme
    z_ramp_fn = _holo_rainbow_rgb if args.style == "holo" else _turbo_rgb
    if mode == "semantic":
        base_rgb = _semantic_rgb(context, labels_render, effective_theme, args.style)
        z_range = None
    else:
        if args.z_range is not None:
            z_lo, z_hi = float(args.z_range[0]), float(args.z_range[1])
        else:
            z_lo = float(np.percentile(xyz_render[:, 2], 1.5))
            z_hi = (
                float(args.holo_z_max)
                if (args.style == "holo" and args.holo_z_max is not None)
                else float(np.percentile(xyz_render[:, 2], 93.0 if args.style == "holo" else 99.0))
            )
        z_range = (z_lo, z_hi)
        base_rgb = z_ramp_fn(xyz_render[:, 2], z_lo, z_hi)

    locked_cameras = {}
    if args.camera_manifest is not None and args.camera_manifest.is_file():
        locked_cameras = json.loads(args.camera_manifest.read_text(encoding="utf-8")).get("cameras", {})

    estimated = [] if args.no_trajectory else rc.load_trajectories(args.trajectory_csv, args.trajectory_label, kind="estimate")
    truth = [] if args.no_trajectory else rc.load_trajectories(args.truth_csv, args.truth_label, kind="truth")

    legend_items: list[tuple[str, tuple[int, int, int], str]] = []
    if mode == "semantic":
        for row in context["classes"]:
            cid = int(row["id"])
            count = int(np.sum(labels == cid))
            if count == 0:
                continue
            pct = count / max(total_points, 1) * 100.0
            rgb_t = rc.hex_to_rgb(row["color"])
            if effective_theme == "light" and cid == 8:
                rgb_t = (148, 163, 184)
            legend_items.append((row["name"], rgb_t, f"{pct:.1f}%"))

    theme = THEMES[effective_theme]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    view_titles = {
        "oblique": "Global 3D Oblique",
        "hero": "Holographic Bird's-Eye" if args.style == "holo" else "Architectural Bird's-Eye (Map Only)",
        "closeup": "Holographic Block Close-Up" if args.style == "holo" else "Urban Block Close-Up (Map Only)",
        "topdown": "Orthographic Top-Down",
    }

    outputs: dict[str, str] = {}
    cameras: dict[str, dict] = {}
    oblique_pil: Image.Image | None = None

    # Precompute solid AO shading once if solid style
    solid_rgb = (
        base_rgb
        if (args.style == "holo" or args.no_ao)
        else _apply_3d_sky_ao_shading(xyz_render, base_rgb, effective_theme)
    )

    session = _OffscreenVTKSession(args.width, args.height)
    try:
        for view in args.views:
            if args.style == "holo":
                view_gain_mul = {"oblique": 1.00, "hero": 0.94, "closeup": 1.08, "topdown": 1.18}[view]
                rad = args.holo_radius * (0.85 if view == "closeup" else (1.10 if view == "topdown" else 1.0))
                rgb_view = _prepare_holo_energy_rgb(base_rgb, labels_render, gain=args.holo_gain * view_gain_mul)
            else:
                rad = (
                    args.closeup_radius
                    if view == "closeup"
                    else (args.topdown_radius if view == "topdown" else args.point_radius)
                )
                rgb_view = solid_rgb

            show_tracks_here = (view in ("oblique", "topdown")) or args.trajectory_on_closeup
            est_here = estimated if show_tracks_here else []
            truth_here = truth if show_tracks_here else []

            traj_legend: list[tuple[str, tuple[int, int, int]]] = []
            for idx_t, (label, _) in enumerate(est_here):
                c = theme["traj_rgb"] if idx_t == 0 else theme["traj_secondary"]
                traj_legend.append((label, tuple(int(round(v * 255)) for v in c)))
            for label, _ in truth_here:
                c = theme["truth_rgb"]
                traj_legend.append((f"{label} (truth)", tuple(int(round(v * 255)) for v in c)))

            raw_img, cam_info = session.render_view(
                xyz=xyz_render,
                rgb=rgb_view,
                labels=labels_render,
                estimated_tracks=est_here,
                truth_tracks=truth_here,
                view=view,
                style=args.style,
                theme_name=effective_theme,
                point_radius=rad,
                tube_radius=args.tube_radius,
                bead_spacing=args.bead_spacing,
                use_edl=args.edl,
                show_grid=not args.no_grid,
                elev_override=args.elev,
                azim_override=args.azim,
                focus_override=args.focus_center,
                locked_cam=locked_cameras.get(view),
            )
            cameras[view] = cam_info

            vt = view_titles[view]
            if show_tracks_here and view in ("hero", "closeup"):
                vt = vt.replace(" (Map Only)", "")
            title_text = f"{args.title or default_title}  ·  {vt}"
            if args.subtitle:
                sub_text = args.subtitle
            elif mode == "semantic":
                sub_text = (
                    f"{len(xyz_render):,} / {total_points:,} real voxels rendered (100%)"
                    if len(xyz_render) == total_points
                    else f"{len(xyz_render):,} / {total_points:,} voxels rendered"
                )
                sub_text += f"  |  Known semantics: {known_mask.mean() * 100:.1f}%  |  Unknown: {unknown_mask.mean() * 100:.1f}%"
            else:
                sub_text = f"{len(xyz_render):,} real points  |  Z: {xyz[:, 2].min():.1f} to {xyz[:, 2].max():.1f} m"

            if args.style == "holo":
                shading_tag = "Holographic Additive Gaussian Splatting + Bloom"
            else:
                shading_tag = "3D Sky-AO + Sun Relief" if not args.no_ao else "Flat Color"
                if args.edl and view != "topdown":
                    shading_tag += " + EDL"
            footer = (
                f"Source: {Path(source).name}  |  Actual map voxels only (no fill or interpolation)  |  "
                f"VTK 9.1 GPU ({shading_tag})  |  {args.width}x{args.height}"
            )

            final_img = _draw_hud(
                raw_img,
                title=title_text,
                subtitle=sub_text,
                footer=footer,
                legend_items=legend_items,
                theme_name=effective_theme,
                show_trajectory_legend=traj_legend,
                z_range=z_range,
                z_ramp_fn=z_ramp_fn,
            )

            out_name = f"{stem}_{view}.png" if args.style == "holo" else f"{stem}_{effective_theme}_{view}.png"
            out_path = output_dir / out_name
            final_img.save(out_path)
            outputs[view] = str(out_path)
            if view == "oblique":
                oblique_pil = final_img
    finally:
        session.close()

    if args.compare_baseline is not None and oblique_pil is not None:
        comp_name = f"{stem}_vs_baseline.png" if args.style == "holo" else f"{stem}_{effective_theme}_vs_baseline.png"
        comp_path = output_dir / comp_name
        _make_comparison_panel(
            args.compare_baseline,
            oblique_pil,
            baseline_label=args.baseline_label,
            hd_label=f"New: VTK GPU {'Holographic' if args.style == 'holo' else '3D Sky-AO'} ({len(xyz_render):,} voxels)",
            output_path=comp_path,
            theme_name=effective_theme,
        )
        outputs["comparison"] = str(comp_path)

    tag = "holo" if args.style == "holo" else effective_theme
    manifest = {
        "schema_version": 1,
        "renderer": "visualization/scripts/render_semantic_hd.py",
        "backend": "VTK 9.1 OpenGL Offscreen + PointGaussianMapper",
        "style": args.style,
        "mode": mode,
        "theme": effective_theme,
        "source": str(Path(source).resolve()),
        "total_points": int(total_points),
        "rendered_points": int(len(xyz_render)),
        "known_fraction": float(known_mask.mean()) if mode == "semantic" else None,
        "unknown_fraction": float(unknown_mask.mean()) if mode == "semantic" else None,
        "resolution": [int(args.width), int(args.height)],
        "cameras": cameras,
        "outputs": outputs,
        "note": "Actual map voxels only; no interpolation, no hole filling; Unknown remains visible.",
    }
    manifest_path = rc.write_json(output_dir / f"render_manifest_{mode}_{tag}.json", manifest)
    print(json.dumps({"outputs": outputs, "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
