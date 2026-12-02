"""Abstract base interface for satellite road network extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..schema import ExtractionResult, GeoTransform


class BaseRoadExtractor(ABC):
    """Common interface shared by SAM-Road and any baseline/alternative extractor."""

    name: str = "base"

    @abstractmethod
    def extract(
        self,
        rgb: np.ndarray,
        geotransform: GeoTransform,
    ) -> ExtractionResult:
        """Run road extraction on an RGB uint8 [H, W, 3] top-down image."""
        raise NotImplementedError
