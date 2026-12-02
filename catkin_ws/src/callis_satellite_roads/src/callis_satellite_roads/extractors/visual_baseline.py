"""Weight-free asphalt-road baseline for top-down RGB imagery."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..schema import ExtractionResult, GeoTransform
from .base import BaseRoadExtractor

# Guards against degenerate georeferencing without dividing by zero.
_EPS = 1e-9


class VisualRoadBaselineExtractor(BaseRoadExtractor):
    """Segment gray asphalt by colour, bridge occlusions, then drop small blobs.

    This is deliberately model-free: it never reads map/world files and needs no
    learned weights, so it also works as a deterministic smoke-test extractor.
    """

    name = "visual_baseline"

    def __init__(
        self,
        min_area_m2: float = 40.0,
        saturation_max: float = 0.22,
        value_min: float = 0.15,
        value_max: float = 0.72,
        closing_px: int = 7,
    ) -> None:
        self.min_area_m2 = float(min_area_m2)
        self.saturation_max = float(saturation_max)
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        self.closing_px = max(1, int(closing_px))

    def _remove_small_components(self, mask: np.ndarray, min_pixels: int) -> np.ndarray:
        """Keep only connected components covering at least min_pixels pixels."""
        labels, component_count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        if not component_count:
            return np.zeros_like(mask, dtype=bool)
        sizes = np.bincount(labels.ravel())
        keep = sizes >= min_pixels
        keep[0] = False
        return keep[labels]

    def _soft_probability(self, value: np.ndarray, saturation: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Turn grayness/darkness evidence into a soft map consistent with the mask."""
        grayness = np.clip(1.0 - saturation / max(self.saturation_max, 1e-6), 0.0, 1.0)
        darkness = np.clip((0.80 - value) / 0.45, 0.0, 1.0)
        floor = np.clip((value - 0.12) / 0.10, 0.0, 1.0)
        prob = ndimage.gaussian_filter(grayness * darkness * floor, sigma=1.0)
        return np.clip(np.where(mask, np.maximum(prob, 0.5), np.minimum(prob * 0.6, 0.49)), 0.0, 1.0)

    def extract(self, rgb: np.ndarray, geotransform: GeoTransform) -> ExtractionResult:
        """Detect asphalt, bridge occlusions, and return soft plus binary roads."""
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError("rgb must have shape [H, W, 3]")
        height, width = rgb.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("rgb must be non-empty")
        pixels = rgb[..., :3].astype(np.float32) / 255.0
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        value = pixels.max(axis=-1)
        saturation = np.where(value > 1e-6, (value - pixels.min(axis=-1)) / np.maximum(value, 1e-6), 0.0)

        vegetation = (green > red * 1.08) & (green > blue * 1.05) & (saturation > 0.10)
        water = (blue > red * 1.10) & (blue > green * 1.05) & (saturation > 0.10)
        asphalt = (
            (saturation <= self.saturation_max)
            & (value >= self.value_min)
            & (value <= self.value_max)
            & ~vegetation
            & ~water
        )

        # Closing bridges parked cars and small tree canopies over the carriageway.
        structure = np.ones((self.closing_px, self.closing_px), dtype=bool)
        mask = ndimage.binary_closing(asphalt, structure=structure)

        pixel_area_m2 = abs(float(geotransform.pixel_size_x_m) * float(geotransform.pixel_size_y_m))
        min_pixels = max(1, int(round(self.min_area_m2 / max(pixel_area_m2, _EPS))))
        mask = self._remove_small_components(mask, min_pixels)
        road_prob = self._soft_probability(value, saturation, mask).astype(np.float32)
        num_components = len(np.unique(ndimage.label(mask)[0][mask])) if mask.any() else 0

        return ExtractionResult(
            extractor_name=self.name,
            road_prob=road_prob,
            road_mask=mask,
            metadata={
                "min_area_m2": self.min_area_m2,
                "pixel_area_m2": round(pixel_area_m2, 6),
                "min_component_pixels": min_pixels,
                "num_components_kept": int(num_components),
                "closing_px": self.closing_px,
                "saturation_max": self.saturation_max,
                "value_range": [self.value_min, self.value_max],
            },
        )