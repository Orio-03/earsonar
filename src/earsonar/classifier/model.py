"""Trained model persistence and inference.

The stored feature_config includes the crop geometry constants, and loading refuses
to proceed when they disagree with live config. Serving a model whose crops were
generated with different geometry produces silently wrong predictions -- the worst
possible failure mode, because nothing looks broken.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .. import paths
from ..errors import ModelMismatch, ModelNotFound
from .features import FeatureExtractor, build_extractor

log = logging.getLogger(__name__)

FORMAT_VERSION = 1

# Geometry values that must match between training and inference, since they change
# what the crop actually contains.
GEOMETRY_KEYS = ("crop_half_scale", "crop_lateral_offset", "crop_vertical_offset", "crop_px")


def geometry_config(detection) -> dict[str, float]:
    return {key: getattr(detection, key) for key in GEOMETRY_KEYS}


@dataclass
class EarClassifier:
    pipeline: Any
    extractor: FeatureExtractor
    geometry: dict[str, float]
    metrics: dict[str, Any]
    meta: dict[str, Any]

    # --- inference ---------------------------------------------------------

    def predict_proba(self, crops: np.ndarray) -> np.ndarray:
        """P(wearing) for each canonical (right-oriented) crop."""
        crops = np.asarray(crops)
        if crops.ndim == 2:
            crops = crops[None, ...]
        features = self.extractor.transform(crops)
        return self.pipeline.predict_proba(features)[:, 1]

    def predict_one(self, crop: np.ndarray) -> float:
        return float(self.predict_proba(crop)[0])

    # --- persistence -------------------------------------------------------

    def save(self, path: Path | None = None) -> Path:
        path = path or paths.model_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": FORMAT_VERSION,
                "pipeline": self.pipeline,
                "feature_config": self.extractor.config(),
                "geometry": self.geometry,
                "metrics": self.metrics,
                "meta": self.meta,
            },
            path,
        )
        log.info("saved model to %s", path)
        return path

    @classmethod
    def load(cls, path: Path | None = None, *, detection=None) -> EarClassifier:
        path = path or paths.model_file()
        if not path.exists():
            raise ModelNotFound(f"no trained model at {path}. Run `earsonar capture` then `earsonar train`.")
        blob = joblib.load(path)
        if blob.get("format_version") != FORMAT_VERSION:
            raise ModelMismatch(
                f"{path} has format_version {blob.get('format_version')}, expected {FORMAT_VERSION}. Retrain."
            )

        model = cls(
            pipeline=blob["pipeline"],
            extractor=build_extractor(blob["feature_config"]),
            geometry=blob.get("geometry", {}),
            metrics=blob.get("metrics", {}),
            meta=blob.get("meta", {}),
        )
        if detection is not None:
            model.require_geometry_match(detection)
        return model

    def require_geometry_match(self, detection) -> None:
        live = geometry_config(detection)
        drift = {
            key: (self.geometry.get(key), live[key])
            for key in GEOMETRY_KEYS
            if self.geometry.get(key) is not None and self.geometry[key] != live[key]
        }
        if drift:
            detail = ", ".join(f"{k}: trained={t} live={live_v}" for k, (t, live_v) in drift.items())
            raise ModelMismatch(
                "the trained model's crop geometry disagrees with your config "
                f"({detail}). The crops would not match what the model learned. "
                "Either restore those values or retrain with `earsonar train`."
            )
