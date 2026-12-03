#!/usr/bin/env python3
"""Generate the static ``callis_western_valley`` Gazebo Classic 9 environment.

The generator is intentionally self-contained: it consumes the analytic scene
kernel in :mod:`callis_sim.western_valley_scene` and writes

* a static Gazebo model package (terrain + road + sidewalk + helipad meshes,
  albedo textures and OGRE materials),
* the SDF 1.6 world with PX4 lockstep physics and every scene asset,
* the ground-truth JSON and the two 105 m AGL survey routes,
* an optional top-down QA preview.

Only Python's standard library, NumPy and Pillow are required.  Matplotlib is
imported lazily and solely for ``--preview``.

Texture orientation contract
----------------------------
OBJ ``vt`` uses ``v=0`` at the bottom of the image and ``v=1`` at the top.  The
terrain image is therefore built with row 0 at ``y=ymax`` and written without
any extra flip, so ``u=(x-xmin)/(xmax-xmin)`` and
``v=(y-ymin)/(ymax-ymin)`` line up with the world exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_SCRIPT_PATH = Path(__file__).resolve()
_PACKAGE_SRC = _SCRIPT_PATH.parents[1] / "src"
if str(_PACKAGE_SRC) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_SRC))

from callis_sim.western_valley_scene import (  # noqa: E402  (path bootstrap above)
    CORE_BOUNDS_M,
    DEFAULT_SEED,
    HELIPAD_CENTER_XY,
    HELIPAD_SIZE_M,
    JUNCTION_NODES,
    ROAD_SKIRT_DEPTH_M,
    ROAD_SURFACE_LIFT_M,
    SIDEWALK_LIFT_M,
    SIDEWALK_SKIRT_DEPTH_M,
    SIDEWALK_WIDTH_M,
    SKIRT_BOUNDS_M,
    WORLD_NAME,
    WesternValleyScene,
)

DEFAULT_REPO_ROOT = Path("/home/s1nyon/code/callis")
MODEL_NAME = "callis_western_valley_env"
TERRAIN_STEP_M = 4.0
TERRAIN_TILES = 3
ROAD_SURFACES = ("asphalt", "rural", "gobi", "desert")
SURFACE_PRIORITY = {"asphalt": 0, "rural": 1, "gobi": 2, "desert": 3}
JUNCTION_SKIP_RADIUS_M = 10.5

# Real local texture sources (relative to maps/gazebo_models_worlds_collection/models).
SOURCE_TEXTURES = {
    "soil_sand": "ocean/materials/textures/soil_sand_0045_01.jpg",
    "forest": "city_terrain/materials/textures/forest.jpg",
    "grass_dry": "grass_plane/materials/textures/grass_dry.png",
    "tarmac": "asphalt_plane/materials/textures/tarmac.png",
}

ROAD_PREVIEW_COLORS = {
    "asphalt": "#3b3b3b",
    "rural": "#b7a98a",
    "gobi": "#b59a63",
    "desert": "#d8bd7a",
}

F32 = np.float32


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _sstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Vectorised smoothstep."""
    t = np.clip((x - F32(edge0)) / F32(max(1e-9, edge1 - edge0)), F32(0.0), F32(1.0))
    return t * t * (F32(3.0) - F32(2.0) * t)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _hash01(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Fast deterministic per-cell hash in [0, 1]."""
    n = ix.astype(np.uint32) * np.uint32(374761393) + iy.astype(np.uint32) * np.uint32(668265263)
    n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
    return (n & np.uint32(0xFFFFFF)).astype(np.float32) / F32(16777215.0)


def _periodic_noise(rng: np.random.Generator, size: int, beta: float = 1.15) -> np.ndarray:
    """Smooth, wrap-around noise in [0, 1] built from a filtered FFT spectrum."""
    white = rng.standard_normal((size, size)).astype(np.float64)
    freq_y = np.fft.fftfreq(size)[:, None]
    freq_x = np.fft.fftfreq(size)[None, :]
    freq = np.sqrt(freq_x * freq_x + freq_y * freq_y)
    freq[0, 0] = 1.0
    spectrum = np.fft.fft2(white) / np.power(freq, beta)
    spectrum[0, 0] = 0.0
    noise = np.real(np.fft.ifft2(spectrum))
    lo, hi = float(np.min(noise)), float(np.max(noise))
    return ((noise - lo) / max(1e-9, hi - lo)).astype(np.float32)


def _noise_image(rng: np.random.Generator, size: int, base_res: int) -> Image.Image:
    """Low-resolution white noise smoothly upsampled to ``size`` (mode L)."""
    small = (rng.random((base_res, base_res)) * 255.0).astype(np.uint8)
    image = Image.fromarray(small, mode="L")
    return image.resize((size, size), Image.BICUBIC)


def _crop_float(image: Image.Image, y0: int, y1: int, size: int) -> np.ndarray:
    """Return RGB crop rows [y0, y1) as float32 in [0, 1]."""
    return np.asarray(image.crop((0, y0, size, y1)), dtype=np.float32) * F32(1.0 / 255.0)


def _crop_gray(image: Image.Image, y0: int, y1: int, size: int) -> np.ndarray:
    return np.asarray(image.crop((0, y0, size, y1)), dtype=np.float32) * F32(1.0 / 255.0)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    _ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


# ---------------------------------------------------------------------------
# Texture generation
# ---------------------------------------------------------------------------

def _fallback_source(kind: str, size: int, rng: np.random.Generator) -> Image.Image:
    """Procedural stand-in used when a local map texture is unavailable."""
    res = 256
    smooth = _noise_image(rng, res, 32).filter(ImageFilter.GaussianBlur(1.4))
    grain = _noise_image(rng, res, res)
    smooth_f = np.asarray(smooth, dtype=np.float32) / F32(255.0)
    grain_f = np.asarray(grain, dtype=np.float32) / F32(255.0)
    if kind == "soil_sand":
        base = np.array([0.55, 0.43, 0.30], dtype=np.float32)
        tint = np.array([0.14, 0.10, 0.07], dtype=np.float32)
    elif kind == "forest":
        base = np.array([0.13, 0.22, 0.10], dtype=np.float32)
        tint = np.array([0.10, 0.13, 0.05], dtype=np.float32)
    elif kind == "grass_dry":
        base = np.array([0.54, 0.50, 0.31], dtype=np.float32)
        tint = np.array([0.12, 0.11, 0.05], dtype=np.float32)
    else:  # tarmac
        base = np.array([0.31, 0.31, 0.31], dtype=np.float32)
        tint = np.array([0.07, 0.07, 0.07], dtype=np.float32)
    rgb = base + tint * (smooth_f[..., None] - 0.5) * 2.0 + (grain_f[..., None] - 0.5) * 0.10
    rgb = np.clip(rgb, 0.0, 1.0)
    image = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    return image.resize((size, size), Image.LANCZOS)


def _load_source_images(
    repo_root: Path,
    size: int,
    rng: np.random.Generator,
) -> Dict[str, Image.Image]:
    model_dir = repo_root / "maps" / "gazebo_models_worlds_collection" / "models"
    images: Dict[str, Image.Image] = {}
    for key, rel in SOURCE_TEXTURES.items():
        path = model_dir / rel
        loaded: Optional[Image.Image] = None
        if path.is_file():
            try:
                with Image.open(path) as source:
                    loaded = source.convert("RGB").resize((size, size), Image.LANCZOS)
            except Exception as exc:  # pragma: no cover - depends on local assets
                print(f"[warn] cannot read texture {path}: {exc}; using procedural fallback")
        else:
            print(f"[warn] texture not found: {path}; using procedural fallback")
        images[key] = loaded if loaded is not None else _fallback_source(key, size, rng)
    return images


def _rural_layer(
    grass: np.ndarray,
    soil: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
) -> np.ndarray:
    """Patchwork farmland with dark field ridges."""
    angle = 0.21
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    u = (xg * cos_a + yg * sin_a) / F32(44.0)
    v = (-xg * sin_a + yg * cos_a) / F32(36.0)
    iu = np.floor(u).astype(np.int32)
    iv = np.floor(v).astype(np.int32)
    h = _hash01(iu, iv)
    h2 = _hash01(iv + np.int32(17), iu - np.int32(31))

    tilled = _sstep(0.40, 0.56, h)
    green = _sstep(0.68, 0.86, h2)
    base = grass * (F32(1.0) - tilled[..., None]) + soil * tilled[..., None]
    tint = (F32(0.86) + F32(0.28) * h2)[..., None]
    base = base * tint + np.array([0.03, 0.05, 0.01], dtype=np.float32) * green[..., None]

    du = np.minimum(u - iu, F32(1.0) - (u - iu)) * F32(44.0)
    dv = np.minimum(v - iv, F32(1.0) - (v - iv)) * F32(36.0)
    border = np.minimum(du, dv)
    ridge = F32(1.0) - _sstep(0.55, 1.8, border)
    dark = np.array([0.17, 0.13, 0.08], dtype=np.float32)
    base = base * (F32(1.0) - F32(0.58) * ridge[..., None]) + dark * F32(0.58) * ridge[..., None]

    rows = F32(0.5) + F32(0.5) * np.sin((xg * F32(0.92) + yg * F32(0.36)) * F32(2.0 * math.pi / 1.7))
    base = base * (F32(0.965) + F32(0.06) * rows[..., None])
    return base


def _blend_biomes(
    xg: np.ndarray,
    yg: np.ndarray,
    weights: Dict[str, np.ndarray],
    sources: Dict[str, Image.Image],
    y0: int,
    y1: int,
    size: int,
    macro: Image.Image,
    mid: Image.Image,
    fine: Image.Image,
) -> np.ndarray:
    tarmac = _crop_float(sources["tarmac"], y0, y1, size)
    grass = _crop_float(sources["grass_dry"], y0, y1, size)
    soil = _crop_float(sources["soil_sand"], y0, y1, size)
    forest = _crop_float(sources["forest"], y0, y1, size)
    m_macro = _crop_gray(macro, y0, y1, size)
    m_mid = _crop_gray(mid, y0, y1, size)
    m_fine = _crop_gray(fine, y0, y1, size)

    # Town: natural warm-grey concrete boulevards with green courtyard/lawn patches.
    park = _sstep(0.50, 0.66, m_macro)
    concrete = tarmac * F32(0.54) + (F32(0.31) + F32(0.14) * m_mid)[..., None]
    concrete = concrete * np.array([1.02, 1.00, 0.96], dtype=np.float32)
    lawn = grass * F32(0.76) + np.array([0.07, 0.13, 0.045], dtype=np.float32)
    town = concrete * (F32(1.0) - F32(0.52) * park[..., None]) + lawn * F32(0.52) * park[..., None]
    town = town * (F32(0.94) + F32(0.12) * m_fine[..., None])

    # Rural: block-structured fields, dark boundaries and subtle crop rows.
    rural = _rural_layer(grass, soil, xg, yg)

    # Forest: deep canopy with mossy mottling and darker tree clumps.
    mottle = _sstep(0.40, 0.72, m_macro)
    moss = grass * F32(0.55) + np.array([0.015, 0.055, 0.010], dtype=np.float32)
    forest_color = forest * (F32(0.80) + F32(0.34) * m_mid[..., None])
    forest_color = forest_color * (F32(1.0) - F32(0.42) * mottle[..., None]) + moss * F32(0.42) * mottle[..., None]
    canopy = _sstep(0.78, 0.96, F32(1.0) - m_macro)
    forest_color = forest_color * (F32(1.0) - F32(0.24) * canopy[..., None])
    forest_color = forest_color * (F32(0.94) + F32(0.12) * m_fine[..., None])

    # Gobi: grey-yellow gravel with reddish-brown eroded patches.
    gravel = soil * F32(0.55) + tarmac * F32(0.45)
    gravel = gravel * np.array([1.08, 0.99, 0.82], dtype=np.float32)
    gobi = gravel * (F32(0.78) + F32(0.36) * m_mid[..., None])
    red = _sstep(0.54, 0.74, m_macro)
    gobi = gobi * (F32(1.0) - F32(0.32) * red[..., None]) + np.array(
        [0.38, 0.21, 0.12], dtype=np.float32
    ) * F32(0.32) * red[..., None]
    gobi = gobi * (F32(0.90) + F32(0.20) * m_fine[..., None])
    bright = m_fine > F32(0.86)
    dark = m_fine < F32(0.16)
    gobi = gobi + bright[..., None].astype(np.float32) * F32(0.06) - dark[..., None].astype(np.float32) * F32(0.04)

    # Desert: pale aeolian sand with wind ripples.
    sand = soil * np.array([1.20, 1.09, 0.82], dtype=np.float32)
    phase = (xg * F32(0.62) + yg * F32(0.28) + F32(10.0) * (m_macro - F32(0.5))) * F32(
        2.0 * math.pi / 11.0
    )
    ripple = np.sin(phase)
    desert = sand * (F32(0.92) + F32(0.10) * ripple[..., None])
    desert = desert * (F32(0.95) + F32(0.09) * m_fine[..., None])

    out = np.zeros_like(tarmac)
    for key, layer in (
        ("town", town),
        ("rural", rural),
        ("forest", forest_color),
        ("gobi", gobi),
        ("desert", desert),
    ):
        out += layer * weights[key].astype(np.float32)[..., None]
    return np.clip(out, F32(0.0), F32(1.0))


def _offset_polyline(xy: np.ndarray, half_width: float) -> np.ndarray:
    """Closed polygon strip around a centreline at a given half width."""
    if len(xy) < 2:
        return xy
    tangents = np.zeros_like(xy)
    tangents[0] = xy[1] - xy[0]
    tangents[-1] = xy[-1] - xy[-2]
    tangents[1:-1] = xy[2:] - xy[:-2]
    norm = np.maximum(1e-9, np.linalg.norm(tangents, axis=1, keepdims=True))
    tangents = tangents / norm
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    left = xy + normals * half_width
    right = xy - normals * half_width
    return np.vstack([left, right[::-1]])


def _draw_road_shoulders(
    base: Image.Image,
    scene: WesternValleyScene,
    size: int,
) -> Image.Image:
    """Composite 0..6 m compacted shoulder rings outside every road edge."""
    xmin, xmax, ymin, ymax = SKIRT_BOUNDS_M
    scale_x = (size - 1) / (xmax - xmin)
    scale_y = (size - 1) / (ymax - ymin)
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    surface_base = {
        "asphalt": np.array([128, 124, 116], dtype=np.float64),
        "rural": np.array([146, 136, 114], dtype=np.float64),
        "gobi": np.array([150, 137, 110], dtype=np.float64),
        "desert": np.array([184, 169, 135], dtype=np.float64),
    }
    # Outer -> inner; inner paints over outer so the 6 m band fades naturally.
    rings = ((6.0, 34), (4.5, 50), (3.0, 66), (1.5, 84), (0.0, 200))
    brightness = (1.06, 0.99, 0.90, 0.80, 0.55)

    for road in scene.roads:
        xy = road.points_xyz[:, :2]
        base_color = surface_base[road.spec.surface]
        for (extra, alpha), factor in zip(rings, brightness):
            half = 0.5 * road.spec.width_m + extra
            polygon = _offset_polyline(xy, half)
            px = (polygon[:, 0] - xmin) * scale_x
            py = (ymax - polygon[:, 1]) * scale_y
            color = tuple(int(np.clip(c * factor, 0, 255)) for c in base_color)
            draw.polygon(list(zip(px.tolist(), py.tolist())), fill=color + (alpha,))

    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def generate_terrain_texture(
    scene: WesternValleyScene,
    size: int,
    sources: Dict[str, Image.Image],
    out_path: Path,
    seed: int,
) -> None:
    xmin, xmax, ymin, ymax = SKIRT_BOUNDS_M
    xs = np.linspace(xmin, xmax, size, dtype=np.float32)
    ys_asc = np.linspace(ymin, ymax, size, dtype=np.float32)

    rng = np.random.default_rng(seed ^ 0x5EEDBEEF)
    macro = _noise_image(rng, size, 64)
    mid = _noise_image(rng, size, 256)
    fine = _noise_image(rng, size, 1024)

    strip_rows = 64
    bands: List[np.ndarray] = []
    for y0 in range(0, size, strip_rows):
        y1 = min(size, y0 + strip_rows)
        rows = y1 - y0
        xg = np.broadcast_to(xs[None, :], (rows, size)).astype(np.float32)
        yg = np.broadcast_to(ys_asc[y0:y1, None], (rows, size)).astype(np.float32)
        weights = scene.biome_weights(xg, yg)
        rgb = _blend_biomes(xg, yg, weights, sources, y0, y1, size, macro, mid, fine)
        bands.append((rgb * 255.0 + 0.5).astype(np.uint8))

    # Rows were built south -> north; flip once so PNG row 0 is y=ymax and OBJ
    # v=1 (image top) maps to v=(y-ymin)/(ymax-ymin) without ambiguity.
    terrain = Image.fromarray(np.flipud(np.vstack(bands)), mode="RGB")
    terrain = _draw_road_shoulders(terrain, scene, size)
    _ensure_parent(out_path)
    terrain.save(out_path, format="PNG", compress_level=4)


def _make_asphalt_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = _periodic_noise(rng, size, 1.5)
    grain = _periodic_noise(rng, size, 0.6)
    base = 52.0 + 16.0 * coarse + 8.0 * (grain - 0.5)
    rgb = np.stack([base, base, base * 1.02], axis=-1)
    aggregate = rng.random((size, size))
    rgb += np.where(aggregate > 0.955, 22.0, 0.0)[..., None]
    rgb -= np.where(aggregate < 0.035, 14.0, 0.0)[..., None]

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    wear = 0.80 + 0.20 * _periodic_noise(rng, size, 1.0)
    paint_wear = 0.78 + 0.22 * _periodic_noise(rng, size, 0.8)
    yellow = np.array([214, 176, 48], dtype=np.float32)
    white = np.array([222, 222, 214], dtype=np.float32)

    for centre in (0.482, 0.518):
        mask = (np.abs(u - centre) < 0.008).astype(np.float32)
        mask = mask * np.clip(paint_wear * 1.1, 0.0, 1.0)
        rgb = rgb * (1.0 - mask[..., None]) + yellow * mask[..., None]
    edge = ((np.abs(u - 0.060) < 0.008) | (np.abs(u - 0.940) < 0.008)).astype(np.float32)
    edge = edge * np.clip(paint_wear, 0.0, 1.0)
    rgb = rgb * (1.0 - edge[..., None]) + white * edge[..., None]

    # Wheel-path polishing and a few dark cracks.
    rut = np.exp(-(((u - 0.31) / 0.055) ** 2)) + np.exp(-(((u - 0.69) / 0.055) ** 2))
    rgb *= (1.0 - 0.09 * rut)[..., None]
    crack = _periodic_noise(rng, size, 0.35)
    rgb -= (crack > 0.965)[..., None].astype(np.float32) * 18.0
    rgb *= wear[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _make_rural_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = _periodic_noise(rng, size, 1.4)
    grain = _periodic_noise(rng, size, 0.55)
    base = 154.0 + 20.0 * (coarse - 0.5) + 7.0 * (grain - 0.5)
    rgb = np.stack([base, base * 0.995, base * 0.955], axis=-1)

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    dirt = np.clip(0.80 + 0.22 * _periodic_noise(rng, size, 0.7), 0.0, 1.0)
    shoulder = ((u < 0.060) | (u > 0.940)).astype(np.float32)
    shoulder_rgb = np.stack(
        [150.0 * dirt + 18.0, 128.0 * dirt + 14.0, 96.0 * dirt + 10.0], axis=-1
    )
    rgb = rgb * (1.0 - shoulder[..., None]) + shoulder_rgb * shoulder[..., None]

    # Transverse expansion joints every half texture (10 m texture period).
    for jv in (0.0, 0.5):
        dist = np.abs(((v - jv + 0.5) % 1.0) - 0.5)
        joint = np.exp(-((dist / 0.0045) ** 2))
        rgb = rgb * (1.0 - 0.42 * joint[..., None])
    # Hairline longitudinal joint at mid slab.
    centre = np.exp(-(((u - 0.50) / 0.0035) ** 2))
    rgb = rgb * (1.0 - 0.28 * centre[..., None])

    patch = _periodic_noise(rng, size, 1.0)
    rgb *= (0.93 + 0.14 * patch)[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _make_gobi_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = _periodic_noise(rng, size, 1.3)
    grain = _periodic_noise(rng, size, 0.5)
    base = np.stack(
        [
            148.0 + 18.0 * (coarse - 0.5),
            136.0 + 16.0 * (coarse - 0.5),
            106.0 + 14.0 * (coarse - 0.5),
        ],
        axis=-1,
    )
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Gravel aggregate.
    pebbles = rng.random((size, size))
    light = pebbles > 0.90
    dark = pebbles < 0.10
    base += light[..., None].astype(np.float32) * np.array([32, 30, 22], dtype=np.float32)
    base -= dark[..., None].astype(np.float32) * np.array([24, 22, 18], dtype=np.float32)
    base *= (0.90 + 0.18 * grain)[..., None]

    # Twin compacted wheel ruts.
    rut = np.exp(-(((u - 0.325) / 0.052) ** 2)) + np.exp(-(((u - 0.675) / 0.052) ** 2))
    base *= (1.0 - 0.16 * rut)[..., None]
    # Clear gravel shoulder edge lines.
    shoulder = ((u > 0.012) & (u < 0.075)) | ((u > 0.925) & (u < 0.988))
    base = base * (1.0 - 0.20 * shoulder[..., None]) + np.array(
        [188, 174, 138], dtype=np.float32
    ) * (0.20 * shoulder[..., None])
    edge_line = (np.abs(u - 0.080) < 0.006) | (np.abs(u - 0.920) < 0.006)
    base *= (1.0 - 0.28 * edge_line[..., None])

    wind = np.sin(v * F32(2.0 * math.pi * 7.0) + coarse * F32(2.0))
    base *= (0.97 + 0.035 * wind)[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def _make_desert_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = _periodic_noise(rng, size, 1.2)
    grain = _periodic_noise(rng, size, 0.45)
    base = np.stack(
        [
            202.0 + 16.0 * (coarse - 0.5),
            184.0 + 14.0 * (coarse - 0.5),
            139.0 + 12.0 * (coarse - 0.5),
        ],
        axis=-1,
    )
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    base *= (0.94 + 0.10 * grain)[..., None]

    # High-contrast twin tyre tracks.
    rut = np.exp(-(((u - 0.305) / 0.048) ** 2)) + np.exp(-(((u - 0.695) / 0.048) ** 2))
    base *= (1.0 - 0.30 * rut)[..., None]
    centre = np.exp(-(((u - 0.50) / 0.060) ** 2))
    base *= (1.0 + 0.05 * centre)[..., None]

    # Wind ripples across the sandy margins.
    margin = ((u < 0.15) | (u > 0.85)).astype(np.float32)
    ripple = np.sin(v * F32(2.0 * math.pi * 9.0) + coarse * F32(3.0) + u * F32(14.0))
    base *= (1.0 + 0.06 * ripple[..., None] * margin[..., None])

    tracks_edge = (np.abs(u - 0.15) < 0.012) | (np.abs(u - 0.85) < 0.012)
    base *= (1.0 - 0.06 * tracks_edge[..., None])
    return np.clip(base, 0, 255).astype(np.uint8)


def _make_sidewalk_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grain = _periodic_noise(rng, size, 0.55)
    rgb = np.stack(
        [180.0 + 14.0 * (grain - 0.5), 180.0 + 14.0 * (grain - 0.5), 176.0 + 13.0 * (grain - 0.5)],
        axis=-1,
    )
    tiles = 4
    tile = size // tiles
    yy, xx = np.mgrid[0:size, 0:size]
    ty = yy // tile
    tx = xx // tile
    tile_hash = _hash01(tx.astype(np.int64), ty.astype(np.int64))
    rgb *= (0.93 + 0.12 * tile_hash)[..., None]
    grout = ((xx % tile) < 2) | ((yy % tile) < 2)
    rgb = rgb * (1.0 - 0.30 * grout[..., None]) + np.array([122, 120, 114], dtype=np.float32) * (
        0.30 * grout[..., None]
    )
    stain = _periodic_noise(rng, size, 1.1)
    rgb *= (0.94 + 0.10 * stain)[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _make_helipad_texture(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = _periodic_noise(rng, size, 1.4)
    base = 66.0 + 10.0 * (coarse - 0.5)
    rgb = np.stack([base, base, base * 1.01], axis=-1)
    grain = rng.random((size, size))
    rgb += np.where(grain > 0.94, 16.0, 0.0)[..., None]
    canvas = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    ss = 2
    draw_img = canvas.resize((size * ss, size * ss), Image.BICUBIC)
    draw = ImageDraw.Draw(draw_img)
    s = size * ss
    centre = s / 2.0
    ring_r = 0.345 * s
    ring_w = 0.048 * s
    draw.ellipse(
        [centre - ring_r, centre - ring_r, centre + ring_r, centre + ring_r],
        outline=(246, 198, 24),
        width=int(ring_w),
    )
    inner_r = 0.255 * s
    draw.ellipse(
        [centre - inner_r, centre - inner_r, centre + inner_r, centre + inner_r],
        outline=(246, 198, 24),
        width=max(2, int(0.010 * s)),
    )
    # Large white H.
    bar_w = 0.085 * s
    bar_h = 0.44 * s
    left_x = centre - 0.20 * s
    right_x = centre + 0.20 * s
    top_y = centre - bar_h / 2.0
    bottom_y = centre + bar_h / 2.0
    draw.rectangle([left_x - bar_w / 2, top_y, left_x + bar_w / 2, bottom_y], fill=(245, 245, 240))
    draw.rectangle([right_x - bar_w / 2, top_y, right_x + bar_w / 2, bottom_y], fill=(245, 245, 240))
    cross_h = 0.09 * s
    draw.rectangle(
        [left_x - bar_w / 2, centre - cross_h / 2, right_x + bar_w / 2, centre + cross_h / 2],
        fill=(245, 245, 240),
    )
    draw.rectangle([0.03 * s, 0.03 * s, 0.97 * s, 0.97 * s], outline=(208, 206, 198), width=max(2, int(0.006 * s)))
    final = np.asarray(draw_img.resize((size, size), Image.LANCZOS), dtype=np.float32)
    worn = _periodic_noise(rng, size, 0.9)
    final *= (0.92 + 0.12 * worn)[..., None]
    return np.clip(final, 0, 255).astype(np.uint8)


def generate_aux_textures(tex_dir: Path, size: int, seed: int) -> Dict[str, Path]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    jobs = {
        "road_asphalt.png": _make_asphalt_texture(512, seed + 11),
        "road_rural.png": _make_rural_texture(512, seed + 22),
        "road_gobi.png": _make_gobi_texture(512, seed + 33),
        "road_desert.png": _make_desert_texture(512, seed + 44),
        "sidewalk_concrete.png": _make_sidewalk_texture(256, seed + 55),
        "helipad_concrete.png": _make_helipad_texture(512, seed + 66),
    }
    paths: Dict[str, Path] = {}
    for name, array in jobs.items():
        path = tex_dir / name
        Image.fromarray(array, mode="RGB").save(path, format="PNG", compress_level=5)
        paths[name] = path
    return paths


def write_material_script(path: Path) -> None:
    header = """// Callis Western Valley OGRE material library.
// Generated by generate_western_valley_world.py - do not edit by hand.
"""
    bodies = []
    materials = (
        ("western_valley/terrain", "terrain_albedo_4k.png", "clamp", "0.66 0.66 0.66 1.0", "0.94 0.94 0.94 1.0"),
        ("western_valley/road_asphalt", "road_asphalt.png", "wrap", "0.70 0.70 0.70 1.0", "0.96 0.96 0.96 1.0"),
        ("western_valley/road_rural", "road_rural.png", "wrap", "0.72 0.72 0.72 1.0", "0.97 0.97 0.97 1.0"),
        ("western_valley/road_gobi", "road_gobi.png", "wrap", "0.72 0.72 0.72 1.0", "0.97 0.97 0.97 1.0"),
        ("western_valley/road_desert", "road_desert.png", "wrap", "0.74 0.74 0.74 1.0", "0.99 0.99 0.99 1.0"),
        ("western_valley/sidewalk", "sidewalk_concrete.png", "wrap", "0.68 0.68 0.68 1.0", "0.94 0.94 0.94 1.0"),
        ("western_valley/helipad", "helipad_concrete.png", "clamp", "0.70 0.70 0.70 1.0", "0.98 0.98 0.98 1.0"),
    )
    for name, texture, address, ambient, diffuse in materials:
        bodies.append(
            f"""material {name}
{{
  technique
  {{
    pass
    {{
      ambient {ambient}
      diffuse {diffuse}
      specular 0.06 0.06 0.06 1.0 2.0
      texture_unit
      {{
        texture {texture}
        filtering anisotropic
        max_anisotropy 8
        tex_address_mode {address}
      }}
    }}
  }}
}}
"""
        )
    _ensure_parent(path)
    path.write_text(header + "\n" + "\n".join(bodies), encoding="utf-8")


# ---------------------------------------------------------------------------
# OBJ mesh construction
# ---------------------------------------------------------------------------

class ObjMesh:
    """Simple indexed-per-face OBJ accumulator (flat-shaded convenience)."""

    __slots__ = ("name", "verts", "uvs", "normals", "faces")

    def __init__(self, name: str) -> None:
        self.name = name
        self.verts: List[Tuple[float, float, float]] = []
        self.uvs: List[Tuple[float, float]] = []
        self.normals: List[Tuple[float, float, float]] = []
        self.faces: List[Tuple[int, ...]] = []

    def add_quad(
        self,
        points: Sequence[Sequence[float]],
        uvs: Sequence[Sequence[float]],
        normal: Sequence[float],
    ) -> None:
        pts = [np.asarray(p, dtype=np.float64) for p in points]
        uvs_list = list(uvs)
        cross = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if float(np.dot(cross, np.asarray(normal, dtype=np.float64))) < 0.0:
            pts = pts[::-1]
            uvs_list = uvs_list[::-1]
        base = len(self.verts) + 1
        n = _normalize(np.asarray(normal, dtype=np.float64))
        for point, uv in zip(pts, uvs_list):
            self.verts.append((float(point[0]), float(point[1]), float(point[2])))
            self.uvs.append((float(uv[0]), float(uv[1])))
            self.normals.append((float(n[0]), float(n[1]), float(n[2])))
        self.faces.append((base, base + 1, base + 2))
        self.faces.append((base, base + 2, base + 3))

    def add_tri(
        self,
        points: Sequence[Sequence[float]],
        uvs: Sequence[Sequence[float]],
        normal: Sequence[float],
    ) -> None:
        pts = [np.asarray(p, dtype=np.float64) for p in points]
        uvs_list = list(uvs)
        cross = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if float(np.dot(cross, np.asarray(normal, dtype=np.float64))) < 0.0:
            pts = [pts[0], pts[2], pts[1]]
            uvs_list = [uvs_list[0], uvs_list[2], uvs_list[1]]
        base = len(self.verts) + 1
        n = _normalize(np.asarray(normal, dtype=np.float64))
        for point, uv in zip(pts, uvs_list):
            self.verts.append((float(point[0]), float(point[1]), float(point[2])))
            self.uvs.append((float(uv[0]), float(uv[1])))
            self.normals.append((float(n[0]), float(n[1]), float(n[2])))
        self.faces.append((base, base + 1, base + 2))

    def write(self, path: Path, header: str) -> None:
        _ensure_parent(path)
        with path.open("w", encoding="ascii", newline="\n") as handle:
            handle.write(header.rstrip() + "\n")
            handle.write(f"o {self.name}\n")
            for x, y, z in self.verts:
                handle.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            for u, v in self.uvs:
                handle.write(f"vt {u:.6f} {v:.6f}\n")
            for nx, ny, nz in self.normals:
                handle.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
            for face in self.faces:
                handle.write("f " + " ".join(f"{i}/{i}/{i}" for i in face) + "\n")


def _terrain_grid(scene: WesternValleyScene) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xmin, xmax, ymin, ymax = SKIRT_BOUNDS_M
    nx = int(round((xmax - xmin) / TERRAIN_STEP_M))
    ny = int(round((ymax - ymin) / TERRAIN_STEP_M))
    xs = xmin + np.arange(nx + 1, dtype=np.float64) * TERRAIN_STEP_M
    ys = ymin + np.arange(ny + 1, dtype=np.float64) * TERRAIN_STEP_M
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_z = scene.terrain_height(grid_x, grid_y)
    return grid_x, grid_y, grid_z


def _split_cells(total: int, parts: int) -> List[int]:
    base = total // parts
    remainder = total % parts
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def _terrain_face_line(indices: np.ndarray) -> str:
    return "f " + " ".join(
        f"{int(index)}/{int(index)}/{int(index)}" for index in indices
    )


def _write_terrain_obj_set(
    mesh_dir: Path,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_z: np.ndarray,
    step_m: float,
    file_suffix: str = "",
) -> List[Tuple[int, int]]:
    xmin, xmax, ymin, ymax = SKIRT_BOUNDS_M
    nx = grid_x.shape[1] - 1
    ny = grid_x.shape[0] - 1
    x_cells = _split_cells(nx, TERRAIN_TILES)
    y_cells = _split_cells(ny, TERRAIN_TILES)

    dz_dx = np.gradient(grid_z, step_m, axis=1)
    dz_dy = np.gradient(grid_z, step_m, axis=0)
    normals = np.stack([-dz_dx, -dz_dy, np.ones_like(grid_z)], axis=-1)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=-1, keepdims=True))

    uu = (grid_x - xmin) / (xmax - xmin)
    vv = (grid_y - ymin) / (ymax - ymin)

    tiles: List[Tuple[int, int]] = []
    for row in range(TERRAIN_TILES):
        j0 = sum(y_cells[:row])
        j1 = j0 + y_cells[row]
        for col in range(TERRAIN_TILES):
            i0 = sum(x_cells[:col])
            i1 = i0 + x_cells[col]
            name = f"western_valley_terrain_r{row}_c{col}{file_suffix}"
            z = grid_z[j0:j1 + 1, i0:i1 + 1]
            verts = np.column_stack(
                [
                    grid_x[j0:j1 + 1, i0:i1 + 1].ravel(),
                    grid_y[j0:j1 + 1, i0:i1 + 1].ravel(),
                    z.ravel(),
                ]
            )
            tile_uv = np.column_stack(
                [
                    uu[j0:j1 + 1, i0:i1 + 1].ravel(),
                    vv[j0:j1 + 1, i0:i1 + 1].ravel(),
                ]
            )
            tile_normals = normals[j0:j1 + 1, i0:i1 + 1].reshape(-1, 3)
            width = i1 - i0 + 1
            height = j1 - j0 + 1
            local = np.arange(width * height, dtype=np.int64).reshape(height, width)
            a = local[:-1, :-1].ravel()
            b = local[:-1, 1:].ravel()
            c = local[1:, 1:].ravel()
            d = local[1:, :-1].ravel()
            faces = np.column_stack([a, b, c, a, c, d]) + 1

            path = mesh_dir / f"terrain_tile_{row}_{col}{file_suffix}.obj"
            _ensure_parent(path)
            with path.open("w", encoding="ascii", newline="\n") as handle:
                handle.write(f"# Callis Western Valley terrain tile ({step_m:.1f} m grid, +Z normals)\n")
                handle.write(f"o {name}\n")
                np.savetxt(handle, verts, fmt="v %.4f %.4f %.4f")
                np.savetxt(handle, tile_uv, fmt="vt %.6f %.6f")
                np.savetxt(handle, tile_normals, fmt="vn %.5f %.5f %.5f")
                handle.write(
                    "\n".join(
                        _terrain_face_line(face[:3]) + "\n" + _terrain_face_line(face[3:])
                        for face in faces
                    )
                )
                handle.write("\n")
            tiles.append((row, col))
    return tiles


def write_terrain_tiles(
    scene: WesternValleyScene,
    mesh_dir: Path,
    grid: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> List[Tuple[int, int]]:
    grid_x, grid_y, grid_z = grid
    tiles = _write_terrain_obj_set(mesh_dir, grid_x, grid_y, grid_z, TERRAIN_STEP_M, file_suffix="")
    # Decoupled 8.0 m collision mesh (4x fewer ODE trimesh triangles; roads/buildings stay full-res)
    col_x = grid_x[::2, ::2]
    col_y = grid_y[::2, ::2]
    col_z = grid_z[::2, ::2]
    _write_terrain_obj_set(mesh_dir, col_x, col_y, col_z, TERRAIN_STEP_M * 2.0, file_suffix="_col")
    return tiles


def _road_mesh(scene: WesternValleyScene) -> Dict[str, ObjMesh]:
    meshes = {surface: ObjMesh(f"western_valley_road_{surface}") for surface in ROAD_SURFACES}
    depth = ROAD_SKIRT_DEPTH_M
    for road in scene.roads:
        mesh = meshes[road.spec.surface]
        xy = road.points_xyz[:, :2]
        z_top = road.points_xyz[:, 2]
        if len(xy) < 2:
            continue
        tangents = road.tangents_xy
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        half_w = 0.5 * road.spec.width_m
        left = xy + normals * half_w
        right = xy - normals * half_w
        v_uv = road.cum_s / 10.0
        z_bottom = z_top - depth

        for i in range(len(xy) - 1):
            v0, v1 = float(v_uv[i]), float(v_uv[i + 1])
            l0 = (left[i, 0], left[i, 1], z_top[i])
            l1 = (left[i + 1, 0], left[i + 1, 1], z_top[i + 1])
            r0 = (right[i, 0], right[i, 1], z_top[i])
            r1 = (right[i + 1, 0], right[i + 1, 1], z_top[i + 1])
            mesh.add_quad([l0, r0, r1, l1], [(0.0, v0), (1.0, v0), (1.0, v1), (0.0, v1)], (0, 0, 1))

            lb0 = (l0[0], l0[1], z_bottom[i])
            lb1 = (l1[0], l1[1], z_bottom[i + 1])
            rb0 = (r0[0], r0[1], z_bottom[i])
            rb1 = (r1[0], r1[1], z_bottom[i + 1])
            n_left = _normalize(np.array([normals[i, 0] + normals[i + 1, 0],
                                          normals[i, 1] + normals[i + 1, 1], 0.0]))
            n_right = -n_left
            mesh.add_quad([l0, l1, lb1, lb0], [(0.0, v0), (1.0, v1), (1.0, v1), (0.0, v0)], n_left)
            mesh.add_quad([r0, rb0, rb1, r1], [(0.0, v0), (0.0, v0), (1.0, v1), (1.0, v1)], n_right)
            mesh.add_quad([lb0, lb1, rb1, rb0], [(0.0, v0), (1.0, v0), (1.0, v1), (0.0, v1)], (0, 0, -1))

        t0 = np.array([tangents[0, 0], tangents[0, 1], 0.0])
        t1 = np.array([tangents[-1, 0], tangents[-1, 1], 0.0])
        z0b = z_top[0] - depth
        z1b = z_top[-1] - depth
        l0 = (left[0, 0], left[0, 1], z_top[0])
        r0 = (right[0, 0], right[0, 1], z_top[0])
        l0b = (left[0, 0], left[0, 1], z0b)
        r0b = (right[0, 0], right[0, 1], z0b)
        ln = (left[-1, 0], left[-1, 1], z_top[-1])
        rn = (right[-1, 0], right[-1, 1], z_top[-1])
        lnb = (left[-1, 0], left[-1, 1], z1b)
        rnb = (right[-1, 0], right[-1, 1], z1b)
        mesh.add_quad([l0, l0b, r0b, r0], [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)], -t0)
        mesh.add_quad([rn, rnb, lnb, ln], [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)], t1)

    _add_junction_disks(scene, meshes)
    return meshes


def _junction_widths(scene: WesternValleyScene) -> Tuple[Dict[str, float], Dict[str, str]]:
    widths: Dict[str, float] = {name: 0.0 for name in JUNCTION_NODES}
    surfaces: Dict[str, List[str]] = {name: [] for name in JUNCTION_NODES}
    for spec in scene.road_specs:
        for node in (spec.start_node, spec.end_node):
            widths[node] = max(widths[node], spec.width_m)
            surfaces[node].append(spec.surface)
    primary = {
        node: min(values, key=lambda surface: SURFACE_PRIORITY[surface])
        for node, values in surfaces.items()
    }
    return widths, primary


def _add_junction_disks(scene: WesternValleyScene, meshes: Dict[str, ObjMesh]) -> None:
    widths, primary = _junction_widths(scene)
    segments = 16
    depth = ROAD_SKIRT_DEPTH_M
    for node, (cx, cy) in JUNCTION_NODES.items():
        radius = 0.55 * widths[node]
        if radius <= 0.0:
            continue
        z_top = scene.terrain_height_scalar(cx, cy) + ROAD_SURFACE_LIFT_M - 0.004
        z_bottom = z_top - depth
        mesh = meshes[primary[node]]
        angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        ring_top = [(cx + radius * math.cos(a), cy + radius * math.sin(a), z_top) for a in angles]
        ring_bottom = [(x, y, z_bottom) for x, y, _ in ring_top]
        centre = (cx, cy, z_top)
        centre_uv = (0.5, 0.5)
        for index in range(segments):
            p0 = ring_top[index]
            p1 = ring_top[(index + 1) % segments]
            uv0 = (0.5 + 0.5 * math.cos(angles[index]), 0.5 + 0.5 * math.sin(angles[index]))
            uv1 = (
                0.5 + 0.5 * math.cos(angles[(index + 1) % segments]),
                0.5 + 0.5 * math.sin(angles[(index + 1) % segments]),
            )
            mesh.add_tri([centre, p0, p1], [centre_uv, uv0, uv1], (0, 0, 1))
            b0 = ring_bottom[index]
            b1 = ring_bottom[(index + 1) % segments]
            n = _normalize(np.array([math.cos(angles[index]), math.sin(angles[index]), 0.0]))
            mesh.add_quad([p0, p1, b1, b0], [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], n)
            mesh.add_tri(
                [(cx, cy, z_bottom), b1, b0],
                [centre_uv, (1.0, 0.0), (0.0, 0.0)],
                (0, 0, -1),
            )


def _sidewalk_mesh(scene: WesternValleyScene) -> ObjMesh:
    mesh = ObjMesh("western_valley_sidewalk")
    junctions = np.asarray(list(JUNCTION_NODES.values()), dtype=np.float64)
    depth = SIDEWALK_SKIRT_DEPTH_M

    for road in scene.roads:
        if not road.spec.has_sidewalk or len(road.points_xyz) < 2:
            continue
        xy = road.points_xyz[:, :2]
        tangents = road.tangents_xy
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        half_w = 0.5 * road.spec.width_m
        valid = np.min(np.linalg.norm(xy[:, None, :] - junctions[None, :, :], axis=2), axis=1) >= JUNCTION_SKIP_RADIUS_M
        if not np.any(valid):
            continue
        inner_offset = half_w + 0.05
        outer_offset = half_w + 0.05 + SIDEWALK_WIDTH_M

        for side in (1.0, -1.0):
            inner_xy = xy + normals * (side * inner_offset)
            outer_xy = xy + normals * (side * outer_offset)
            all_xy = np.vstack([inner_xy, outer_xy])
            heights = scene.terrain_height(all_xy[:, 0], all_xy[:, 1]) + SIDEWALK_LIFT_M
            z_inner = heights[:len(xy)]
            z_outer = heights[len(xy):]

            index = 0
            while index < len(xy):
                if not valid[index]:
                    index += 1
                    continue
                run_end = index
                while run_end + 1 < len(xy) and valid[run_end + 1]:
                    run_end += 1
                if run_end > index:
                    for i in range(index, run_end):
                        i0, i1 = i, i + 1
                        inner0 = (inner_xy[i0, 0], inner_xy[i0, 1], z_inner[i0])
                        inner1 = (inner_xy[i1, 0], inner_xy[i1, 1], z_inner[i1])
                        outer0 = (outer_xy[i0, 0], outer_xy[i0, 1], z_outer[i0])
                        outer1 = (outer_xy[i1, 0], outer_xy[i1, 1], z_outer[i1])
                        u0 = float(road.cum_s[i0] / SIDEWALK_WIDTH_M)
                        u1 = float(road.cum_s[i1] / SIDEWALK_WIDTH_M)
                        if side > 0:
                            top_order = [inner0, inner1, outer1, outer0]
                            uvs = [(0.0, u0), (0.0, u1), (1.0, u1), (1.0, u0)]
                        else:
                            top_order = [inner0, outer0, outer1, inner1]
                            uvs = [(0.0, u0), (1.0, u0), (1.0, u1), (0.0, u1)]
                        mesh.add_quad(top_order, uvs, (0, 0, 1))

                        n_avg = _normalize(np.array([normals[i0, 0] + normals[i1, 0],
                                                     normals[i0, 1] + normals[i1, 1], 0.0]))
                        inner_normal = -n_avg * side
                        outer_normal = n_avg * side
                        inner0b = (inner0[0], inner0[1], inner0[2] - depth)
                        inner1b = (inner1[0], inner1[1], inner1[2] - depth)
                        outer0b = (outer0[0], outer0[1], outer0[2] - depth)
                        outer1b = (outer1[0], outer1[1], outer1[2] - depth)
                        mesh.add_quad(
                            [inner0, inner1, inner1b, inner0b],
                            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                            inner_normal,
                        )
                        mesh.add_quad(
                            [outer0, outer0b, outer1b, outer1],
                            [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)],
                            outer_normal,
                        )

                    # Caps close both ends of the run.
                    i0, i1 = index, run_end
                    inner0 = (inner_xy[i0, 0], inner_xy[i0, 1], z_inner[i0])
                    inner1 = (inner_xy[i1, 0], inner_xy[i1, 1], z_inner[i1])
                    outer0 = (outer_xy[i0, 0], outer_xy[i0, 1], z_outer[i0])
                    outer1 = (outer_xy[i1, 0], outer_xy[i1, 1], z_outer[i1])
                    inner0b = (inner0[0], inner0[1], inner0[2] - depth)
                    inner1b = (inner1[0], inner1[1], inner1[2] - depth)
                    outer0b = (outer0[0], outer0[1], outer0[2] - depth)
                    outer1b = (outer1[0], outer1[1], outer1[2] - depth)
                    t_start = np.array([tangents[i0, 0], tangents[i0, 1], 0.0])
                    t_end = np.array([tangents[i1, 0], tangents[i1, 1], 0.0])
                    mesh.add_quad(
                        [inner0, outer0, outer0b, inner0b],
                        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
                        -t_start,
                    )
                    mesh.add_quad(
                        [inner1, inner1b, outer1b, outer1],
                        [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)],
                        t_end,
                    )
                index = run_end + 1
    return mesh


def _helipad_mesh() -> ObjMesh:
    mesh = ObjMesh("western_valley_helipad")
    cx, cy = HELIPAD_CENTER_XY
    half = 0.5 * HELIPAD_SIZE_M
    z_top = 0.035
    depth = SIDEWALK_SKIRT_DEPTH_M
    z_bottom = z_top - depth
    corners_top = [
        (cx - half, cy - half, z_top),
        (cx + half, cy - half, z_top),
        (cx + half, cy + half, z_top),
        (cx - half, cy + half, z_top),
    ]
    corners_bottom = [(x, y, z_bottom) for x, y, _ in corners_top]
    mesh.add_quad(corners_top, [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1))
    for index in range(4):
        p0 = corners_top[index]
        p1 = corners_top[(index + 1) % 4]
        b0 = corners_bottom[index]
        b1 = corners_bottom[(index + 1) % 4]
        edge = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0])
        outward = np.array([edge[1], -edge[0], 0.0])
        if outward[0] * (p0[0] - cx) + outward[1] * (p0[1] - cy) < 0:
            outward = -outward
        mesh.add_quad([p0, p1, b1, b0], [(0, 0), (1, 0), (1, 1), (0, 1)], outward)
    mesh.add_quad(corners_bottom[::-1], [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, -1))
    return mesh


# ---------------------------------------------------------------------------
# SDF / world / JSON writers
# ---------------------------------------------------------------------------

def _model_visual_material(script_name: str) -> str:
    return (
        "          <material>\n"
        "            <script>\n"
        f"              <uri>model://{MODEL_NAME}/materials/scripts</uri>\n"
        f"              <uri>model://{MODEL_NAME}/materials/textures</uri>\n"
        f"              <name>{script_name}</name>\n"
        "            </script>\n"
        "          </material>\n"
    )


def _sdf_link(
    name: str,
    mesh_file: str,
    material: str,
    collision_mesh_file: Optional[str] = None,
) -> str:
    vis_uri = f"model://{MODEL_NAME}/meshes/{mesh_file}"
    col_uri = f"model://{MODEL_NAME}/meshes/{collision_mesh_file or mesh_file}"
    return (
        f"    <link name=\"{name}\">\n"
        "      <pose>0 0 0 0 0 0</pose>\n"
        "      <visual name=\"visual\">\n"
        "        <cast_shadows>false</cast_shadows>\n"
        "        <geometry>\n"
        f"          <mesh><uri>{vis_uri}</uri></mesh>\n"
        "        </geometry>\n"
        + _model_visual_material(material)
        + "      </visual>\n"
        "      <collision name=\"collision\">\n"
        "        <geometry>\n"
        f"          <mesh><uri>{col_uri}</uri></mesh>\n"
        "        </geometry>\n"
        "        <surface><friction><ode><mu>0.9</mu><mu2>0.9</mu2></ode></friction></surface>\n"
        "      </collision>\n"
        "    </link>\n"
    )


def write_model_sdf(path: Path) -> None:
    links: List[str] = []
    for row in range(TERRAIN_TILES):
        for col in range(TERRAIN_TILES):
            links.append(
                _sdf_link(
                    f"western_valley_terrain_r{row}_c{col}",
                    f"terrain_tile_{row}_{col}.obj",
                    "western_valley/terrain",
                    collision_mesh_file=f"terrain_tile_{row}_{col}_col.obj",
                )
            )
    for surface in ROAD_SURFACES:
        links.append(
            _sdf_link(
                f"western_valley_road_{surface}",
                f"road_{surface}.obj",
                f"western_valley/road_{surface}",
            )
        )
    links.append(_sdf_link("western_valley_sidewalk", "sidewalk.obj", "western_valley/sidewalk"))
    links.append(_sdf_link("western_valley_helipad", "helipad.obj", "western_valley/helipad"))

    sdf = (
        "<?xml version=\"1.0\" ?>\n"
        "<sdf version=\"1.6\">\n"
        f"  <model name=\"{MODEL_NAME}\">\n"
        "    <static>true</static>\n"
        "    <allow_auto_disable>true</allow_auto_disable>\n"
        + "".join(links)
        + "  </model>\n"
        "</sdf>\n"
    )
    _ensure_parent(path)
    path.write_text(sdf, encoding="utf-8")


def write_model_config(path: Path) -> None:
    text = f"""<?xml version="1.0"?>
<model>
  <name>{MODEL_NAME}</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <author>
    <name>Callis</name>
    <email>callis@localhost</email>
  </author>
  <description>
    Callis Western Valley high-altitude multi-biome environment: 1 km x 900 m
    graded terrain (3x3 tiles, 4 m grid), asphalt/rural/gobi/desert roads with
    junction disks, town sidewalks, emergency helipad and blended 4K albedo.
  </description>
</model>
"""
    _ensure_parent(path)
    path.write_text(text, encoding="utf-8")


def write_world(path: Path, scene: WesternValleyScene) -> None:
    lines: List[str] = []
    lines.append("<?xml version=\"1.0\" ?>")
    lines.append("<!-- Callis Western Valley: PX4 v1.14.4 250 Hz lockstep, 105 m AGL survey -->")
    lines.append("<sdf version=\"1.6\">")
    lines.append(f"  <world name=\"{WORLD_NAME}\">")
    lines.append("    <physics name=\"px4_lockstep_250hz\" type=\"ode\">")
    lines.append("      <max_step_size>0.004</max_step_size>")
    lines.append("      <real_time_factor>1</real_time_factor>")
    lines.append("      <real_time_update_rate>250</real_time_update_rate>")
    lines.append("      <ode>")
    lines.append("        <solver>")
    lines.append("          <type>quick</type>")
    lines.append("          <iters>100</iters>")
    lines.append("          <sor>1.3</sor>")
    lines.append("        </solver>")
    lines.append("      </ode>")
    lines.append("    </physics>")
    lines.append("    <gravity>0 0 -9.8066</gravity>")
    lines.append("    <magnetic_field>6.0e-6 2.3e-5 -4.2e-5</magnetic_field>")
    lines.append("    <scene>")
    lines.append("      <ambient>0.72 0.72 0.72 1</ambient>")
    lines.append("      <background>0.78 0.86 0.95 1</background>")
    lines.append("      <shadows>true</shadows>")
    lines.append("    </scene>")
    lines.append("    <light type=\"directional\" name=\"sun\">")
    lines.append("      <cast_shadows>true</cast_shadows>")
    lines.append("      <pose>0 0 250 0 0 0</pose>")
    lines.append("      <diffuse>0.90 0.90 0.88 1</diffuse>")
    lines.append("      <specular>0.16 0.16 0.14 1</specular>")
    lines.append("      <attenuation>")
    lines.append("        <range>1000</range>")
    lines.append("        <constant>0.9</constant>")
    lines.append("        <linear>0.0</linear>")
    lines.append("        <quadratic>0.0</quadratic>")
    lines.append("      </attenuation>")
    lines.append("      <direction>-0.45 0.15 -0.85</direction>")
    lines.append("    </light>")
    lines.append("    <include>")
    lines.append(f"      <name>{MODEL_NAME}</name>")
    lines.append(f"      <uri>model://{MODEL_NAME}</uri>")
    lines.append("      <pose>0 0 0 0 0 0</pose>")
    lines.append("      <static>true</static>")
    lines.append("    </include>")

    for asset in scene.assets:
        lines.append("    <include>")
        lines.append(f"      <name>{asset.name}</name>")
        lines.append(f"      <uri>{asset.uri}</uri>")
        lines.append(
            f"      <pose>{asset.x:.4f} {asset.y:.4f} {asset.z:.4f} 0 0 {asset.yaw:.6f}</pose>"
        )
        lines.append("      <static>true</static>")
        lines.append("    </include>")
    lines.append("  </world>")
    lines.append("</sdf>")
    _ensure_parent(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_preview(
    path: Path,
    scene: WesternValleyScene,
    terrain_png: Path,
    grid: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
    except ImportError:
        print("[warn] matplotlib is not available; --preview skipped")
        return False

    xmin, xmax, ymin, ymax = SKIRT_BOUNDS_M
    with Image.open(terrain_png) as source:
        image = source.convert("RGB")
        image.thumbnail((1800, 1800), Image.LANCZOS)
        preview = np.asarray(image)

    fig, ax = plt.subplots(figsize=(13.5, 12.0), dpi=140)
    ax.imshow(preview, extent=(xmin, xmax, ymin, ymax), origin="upper", interpolation="bilinear")
    grid_x, grid_y, grid_z = grid
    ax.contour(grid_x, grid_y, grid_z, levels=14, colors="black", linewidths=0.35, alpha=0.22)

    for road in scene.roads:
        xy = road.points_xyz[:, :2]
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=ROAD_PREVIEW_COLORS[road.spec.surface],
            linewidth=max(1.2, road.spec.width_m * 0.20),
            alpha=0.95,
            solid_capstyle="round",
        )
        mid = len(xy) // 2
        ax.annotate(
            road.spec.road_id,
            (xy[mid, 0], xy[mid, 1]),
            fontsize=4.3,
            color="#202020",
            ha="center",
            va="center",
            alpha=0.85,
        )

    for name, (jx, jy) in JUNCTION_NODES.items():
        ax.plot(jx, jy, marker="o", markersize=4.0, color="#c1121f", zorder=5)
        ax.annotate(
            name,
            (jx, jy),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=5.4,
            color="#7f0000",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65),
            zorder=6,
        )

    category_style = {
        "building": ("#d1495b", 18.0),
        "vegetation": ("#2d6a4f", 9.0),
        "vehicle": ("#0077b6", 9.0),
        "other": ("#f4a261", 10.0),
    }
    for asset in scene.assets:
        color, size = category_style.get(asset.category, ("#888888", 8.0))
        ax.scatter(asset.x, asset.y, s=size, c=color, alpha=0.78, linewidths=0.0, zorder=4)

    cx, cy = HELIPAD_CENTER_XY
    ax.add_patch(
        Rectangle(
            (cx - HELIPAD_SIZE_M / 2, cy - HELIPAD_SIZE_M / 2),
            HELIPAD_SIZE_M,
            HELIPAD_SIZE_M,
            fill=False,
            edgecolor="#ffd000",
            linewidth=1.4,
            zorder=7,
        )
    )
    ax.annotate("HELIPAD", (cx, cy), xytext=(6, -10), textcoords="offset points",
                fontsize=5.5, color="#7a5c00", fontweight="bold", zorder=8)

    handles = [
        Line2D([0], [0], color=ROAD_PREVIEW_COLORS[surface], lw=2.6, label=f"{surface} road")
        for surface in ROAD_SURFACES
    ] + [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=style[0], markersize=6,
               label=category)
        for category, style in category_style.items()
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6.5, framealpha=0.85, ncol=2)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("X / m (east)")
    ax.set_ylabel("Y / m (north)")
    ax.set_title(
        "Callis Western Valley - top-down layout QA\n"
        f"{len(scene.roads)} roads / {len(JUNCTION_NODES)} junctions / "
        f"{len(scene.assets)} assets / 4 m terrain grid",
        fontsize=10.5,
    )
    ax.grid(color="white", alpha=0.12, linewidth=0.4)
    fig.tight_layout()
    _ensure_parent(path)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# CLI / orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the Callis Western Valley Gazebo Classic 9 world and assets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Callis repository root used to resolve default output paths and map textures.",
    )
    parser.add_argument("--model-dir", default=None, help="Output static model package directory.")
    parser.add_argument("--world", default=None, help="Output .world file.")
    parser.add_argument("--gt", default=None, help="Output ground-truth JSON file.")
    parser.add_argument("--route", default=None, help="Output full survey route JSON.")
    parser.add_argument("--quick-route", default=None, help="Output quick survey route JSON.")
    parser.add_argument("--preview", default=None, help="Optional top-down QA PNG path.")
    parser.add_argument(
        "--tex-size",
        "--texture-size",
        dest="tex_size",
        type=int,
        choices=(2048, 4096),
        default=4096,
        help="Terrain albedo edge length in pixels.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Scene generation seed.")
    return parser.parse_args(argv)


def _resolve_outputs(args: argparse.Namespace) -> Dict[str, Path]:
    repo = Path(args.repo_root).expanduser().resolve()
    sim = repo / "catkin_ws" / "src" / "callis_sim"
    survey = repo / "catkin_ws" / "src" / "callis_uav_survey" / "config"
    return {
        "repo": repo,
        "model": Path(args.model_dir).expanduser().resolve()
        if args.model_dir
        else sim / "models" / MODEL_NAME,
        "world": Path(args.world).expanduser().resolve()
        if args.world
        else sim / "worlds" / "callis_western_valley.world",
        "gt": Path(args.gt).expanduser().resolve()
        if args.gt
        else sim / "config" / "western_valley_gt.json",
        "route": Path(args.route).expanduser().resolve()
        if args.route
        else survey / "callis_m400_105m_western_valley_route.json",
        "quick_route": Path(args.quick_route).expanduser().resolve()
        if args.quick_route
        else survey / "callis_m400_105m_western_valley_quick_route.json",
        "preview": Path(args.preview).expanduser().resolve() if args.preview else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    start = time.perf_counter()
    outputs = _resolve_outputs(args)
    model_dir: Path = outputs["model"]
    mesh_dir = model_dir / "meshes"
    texture_dir = model_dir / "materials" / "textures"
    script_dir = model_dir / "materials" / "scripts"
    for directory in (mesh_dir, texture_dir, script_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Building scene (seed={args.seed}) ...")
    scene = WesternValleyScene(seed=args.seed)
    total_road_km = sum(road.length_m for road in scene.roads) / 1000.0
    print(
        f"      {len(scene.roads)} road segments, {total_road_km:.2f} km, "
        f"{len(JUNCTION_NODES)} junctions, {len(scene.assets)} assets"
    )

    print(f"[2/6] Generating {args.tex_size}x{args.tex_size} blended terrain albedo ...")
    rng = np.random.default_rng(args.seed ^ 0xA11CE)
    sources = _load_source_images(outputs["repo"], args.tex_size, rng)
    terrain_png = texture_dir / "terrain_albedo_4k.png"
    generate_terrain_texture(scene, args.tex_size, sources, terrain_png, args.seed)
    generate_aux_textures(texture_dir, args.tex_size, args.seed)
    write_material_script(script_dir / "western_valley.material")

    print("[3/6] Building terrain tiles, roads, sidewalks and helipad ...")
    grid = _terrain_grid(scene)
    tiles = write_terrain_tiles(scene, mesh_dir, grid)
    road_meshes = _road_mesh(scene)
    for surface, mesh in road_meshes.items():
        mesh.write(mesh_dir / f"road_{surface}.obj", f"# Callis Western Valley {surface} road + junction disks")
    sidewalk = _sidewalk_mesh(scene)
    sidewalk.write(mesh_dir / "sidewalk.obj", "# Callis Western Valley concrete sidewalks")
    helipad = _helipad_mesh()
    helipad.write(mesh_dir / "helipad.obj", "# Callis Western Valley emergency helipad")

    write_model_sdf(model_dir / "model.sdf")
    write_model_config(model_dir / "model.config")

    print("[4/6] Writing Gazebo world and ground truth ...")
    write_world(outputs["world"], scene)
    ground_truth = scene.build_ground_truth(str(outputs["world"]))
    _write_json(outputs["gt"], ground_truth)

    print("[5/6] Writing survey routes ...")
    route = scene.build_survey_route(
        "callis_m400_105m_western_valley_route",
        str(outputs["world"]),
        str(outputs["gt"]),
        alt_agl_m=105.0,
        speed_mps=10.0,
        quick=False,
    )
    quick_route = scene.build_survey_route(
        "callis_m400_105m_western_valley_quick_route",
        str(outputs["world"]),
        str(outputs["gt"]),
        alt_agl_m=105.0,
        speed_mps=10.0,
        quick=True,
    )
    _write_json(outputs["route"], route)
    _write_json(outputs["quick_route"], quick_route)

    preview_ok = False
    if outputs["preview"] is not None:
        print("[6/6] Rendering QA preview ...")
        preview_ok = write_preview(outputs["preview"], scene, terrain_png, grid)
    else:
        print("[6/6] Preview not requested (use --preview <png> to enable).")

    terrain_tris = (grid[0].shape[1] - 1) * (grid[0].shape[0] - 1) * 2
    road_faces = sum(len(mesh.faces) for mesh in road_meshes.values())
    elapsed = time.perf_counter() - start
    print()
    print("=== Callis Western Valley generation summary ===")
    print(f"  model package       : {model_dir}")
    print(f"  world               : {outputs['world']}")
    print(f"  ground truth        : {outputs['gt']}")
    print(f"  full route          : {outputs['route']}  ({route['total_horizontal_length_m']} m)")
    print(f"  quick route         : {outputs['quick_route']}  ({quick_route['total_horizontal_length_m']} m)")
    if preview_ok:
        print(f"  preview             : {outputs['preview']}")
    print(f"  terrain             : {args.tex_size}x{args.tex_size} albedo, "
          f"{len(tiles)} tiles ({TERRAIN_TILES}x{TERRAIN_TILES}), 4.0 m grid, {terrain_tris} triangles")
    print(f"  roads               : {len(scene.roads)} segments / {total_road_km:.2f} km, "
          f"{len(JUNCTION_NODES)} junction disks, {road_faces} road faces")
    print(f"  sidewalk / helipad  : {len(sidewalk.faces)} / {len(helipad.faces)} faces")
    print(f"  assets in world     : {len(scene.assets)} static includes")
    print(f"  ground-truth roads  : {ground_truth['summary']['road_segments']} segments, "
          f"{ground_truth['summary']['total_road_length_m']:.1f} m")
    print(f"  route waypoints     : {len(route['waypoints'])} full / {len(quick_route['waypoints'])} quick")
    print(f"  elapsed             : {elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())