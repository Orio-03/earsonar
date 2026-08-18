"""Feature extraction for ear crops.

HOG rather than raw pixels or a CNN. The reasoning:

- The dataset is a few thousand 64x64 crops -- far below CNN-from-scratch territory.
- HOG's L2-Hys block normalisation is contrast-invariant, which is exactly the right
  property for "desk lamp on vs off".
- Camera, desk, and subject never change, so a low-variance linear model on good
  features beats a high-capacity one that can overfit the room.

The FeatureExtractor protocol exists so swapping in ONNX MobileNet embeddings is a
config value plus a retrain, not a refactor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class FeatureExtractor(Protocol):
    name: str

    def transform(self, crops: np.ndarray) -> np.ndarray:
        """(N, H, W) uint8 grayscale crops -> (N, D) float32 features."""
        ...

    def config(self) -> dict:
        """Everything needed to reproduce these features exactly."""
        ...


@dataclass
class HogExtractor:
    """OpenCV HOG. At 64x64 with these parameters the descriptor is 1764-d."""

    crop_px: int = 64
    cell: int = 8
    block: int = 16
    block_stride: int = 8
    bins: int = 9
    name: str = field(default="hog", init=False)

    def __post_init__(self) -> None:
        self._hog = cv2.HOGDescriptor(
            (self.crop_px, self.crop_px),
            (self.block, self.block),
            (self.block_stride, self.block_stride),
            (self.cell, self.cell),
            self.bins,
        )

    @property
    def n_features(self) -> int:
        return int(self._hog.getDescriptorSize())

    def transform(self, crops: np.ndarray) -> np.ndarray:
        crops = np.asarray(crops)
        if crops.ndim == 2:
            crops = crops[None, ...]
        out = np.empty((len(crops), self.n_features), dtype=np.float32)
        for i, crop in enumerate(crops):
            if crop.dtype != np.uint8:
                crop = np.clip(crop, 0, 255).astype(np.uint8)
            if crop.shape != (self.crop_px, self.crop_px):
                crop = cv2.resize(crop, (self.crop_px, self.crop_px), interpolation=cv2.INTER_AREA)
            out[i] = self._hog.compute(crop).ravel()
        return out

    def config(self) -> dict:
        return {
            "name": self.name,
            "crop_px": self.crop_px,
            "cell": self.cell,
            "block": self.block,
            "block_stride": self.block_stride,
            "bins": self.bins,
            "n_features": self.n_features,
        }


def build_extractor(cfg: dict | None = None) -> FeatureExtractor:
    cfg = dict(cfg or {})
    name = cfg.pop("name", "hog")
    cfg.pop("n_features", None)
    if name != "hog":
        raise ValueError(f"unknown feature extractor {name!r}")
    return HogExtractor(**cfg)
