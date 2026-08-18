"""End-to-end training pipeline on a synthetic session.

This exercises load_dataset -> features -> split -> fit -> evaluate -> save/load
without a camera, so real captured data does not run this code path for the first time.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from earsonar.classifier import train as train_mod
from earsonar.classifier.features import HogExtractor
from earsonar.classifier.model import EarClassifier, geometry_config
from earsonar.config import DetectionConfig
from earsonar.errors import ModelMismatch
from earsonar.vision.geometry import (
    CHIN_IDX,
    FOREHEAD_IDX,
    LEFT_TRAGION_IDX,
    NOSE_BRIDGE_IDX,
    RIGHT_TRAGION_IDX,
)

W, H = 640, 480
DET = DetectionConfig()


def face_points(cx=320.0, cy=240.0, height=200.0) -> np.ndarray:
    pts = np.zeros((478, 2), dtype=np.float64)
    pts[FOREHEAD_IDX] = (cx, cy - height / 2)
    pts[CHIN_IDX] = (cx, cy + height / 2)
    pts[NOSE_BRIDGE_IDX] = (cx, cy - height * 0.1)
    for i in RIGHT_TRAGION_IDX:
        pts[i] = (cx - height * 0.4, cy)
    for i in LEFT_TRAGION_IDX:
        pts[i] = (cx + height * 0.4, cy)
    return pts


def make_frame(points, wearing: bool, rng) -> np.ndarray:
    """A textured head-ish scene, with a dark blob at each ear when 'wearing'."""
    frame = rng.integers(90, 150, (H, W, 3), dtype=np.uint8)
    cv2.ellipse(frame, (320, 240), (95, 120), 0, 0, 360, (170, 165, 160), -1)
    for idx_group in (RIGHT_TRAGION_IDX, LEFT_TRAGION_IDX):
        anchor = points[list(idx_group)].mean(axis=0)
        # The ear itself.
        cv2.circle(frame, tuple(anchor.astype(int)), 22, (150, 145, 140), -1)
        if wearing:
            # The earbud: a dark blob plus a cable descending.
            cv2.circle(frame, tuple(anchor.astype(int)), 11, (35, 35, 38), -1)
            cv2.line(
                frame, tuple(anchor.astype(int)), tuple((anchor + [0, 70]).astype(int)), (240, 240, 240), 2
            )
    return frame


def write_session(root, name: str, n_per_class: int, rng, scenarios=("neutral",)):
    session = root / name
    (session / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    i = 0
    for scenario in scenarios:
        for wearing in (True, False):
            for _ in range(n_per_class):
                i += 1
                jitter = rng.normal(0, 3, 2)
                points = face_points(320.0 + jitter[0], 240.0 + jitter[1], 200.0)
                frame = make_frame(points, wearing, rng)
                fname = f"{i:06d}.png"
                cv2.imwrite(str(session / "frames" / fname), frame)
                label = "wearing" if wearing else "not_wearing"
                rows.append(
                    {
                        "frame_file": fname,
                        "t": float(i),
                        "label_left": label,
                        "label_right": label,
                        "scenario_tag": scenario,
                        "yaw": 0.0,
                        "pitch": 0.0,
                        "roll": 0.0,
                        "frame_size": [W, H],
                        "crop_half_scale": DET.crop_half_scale,
                        "landmarks": np.round(points, 2).tolist(),
                    }
                )
    (session / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return session


@pytest.fixture
def sessions(tmp_path):
    rng = np.random.default_rng(7)
    root = tmp_path / "sessions"
    write_session(root, "20260101-000000-aaa", 14, rng)
    write_session(root, "20260102-000000-bbb", 14, rng)
    return root


# --- dataset ---------------------------------------------------------------


def test_load_dataset_builds_crops_for_both_ears(sessions):
    data = train_mod.load_dataset(sessions, DET)
    # 2 sessions x 2 classes x 14 frames x 2 ears
    assert len(data) == 112
    assert data.n_sessions == 2
    assert set(data.sides.tolist()) == {"left", "right"}
    assert data.X.shape[1:] == (DET.crop_px, DET.crop_px)
    assert data.y.sum() == 56


def test_load_dataset_errors_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError, match="no capture sessions"):
        train_mod.load_dataset(tmp_path / "nothing", DET)


def test_crops_are_regenerated_from_current_geometry(sessions):
    """Changing crop geometry must change the crops without re-capturing."""
    small = train_mod.load_dataset(sessions, DetectionConfig(crop_px=32))
    assert small.X.shape[1:] == (32, 32)


# --- splitting -------------------------------------------------------------


def test_split_is_grouped_by_session(sessions):
    data = train_mod.load_dataset(sessions, DET)
    train_idx, test_idx, unit = train_mod.split_indices(data)
    assert unit == "session"
    # The decisive property: no session appears on both sides of the split.
    assert not set(data.groups[train_idx]) & set(data.groups[test_idx])


def test_single_session_falls_back_to_clips_not_random(tmp_path):
    """A random split on one session reports memorisation, so clips are the fallback."""
    rng = np.random.default_rng(3)
    root = tmp_path / "one"
    write_session(root, "20260101-000000-solo", 14, rng, scenarios=("neutral", "lean_back"))
    data = train_mod.load_dataset(root, DET)
    train_idx, test_idx, unit = train_mod.split_indices(data)
    assert unit == "clip"
    assert not set(data.clips[train_idx]) & set(data.clips[test_idx])


def test_clips_are_detected_from_timestamps(tmp_path):
    rng = np.random.default_rng(5)
    root = tmp_path / "clips"
    write_session(root, "20260101-000000-aaa", 6, rng, scenarios=("neutral", "lean_back"))
    data = train_mod.load_dataset(root, DET)
    # Two scenarios x two labels, each a contiguous run -> at least four clips.
    assert data.n_clips >= 4
    assert all("#" in c for c in data.clips)


# --- features and fitting --------------------------------------------------


def test_hog_descriptor_size_and_determinism(sessions):
    data = train_mod.load_dataset(sessions, DET)
    extractor = HogExtractor(crop_px=DET.crop_px)
    assert extractor.n_features == 1764
    a = extractor.transform(data.X[:4])
    b = extractor.transform(data.X[:4])
    assert a.shape == (4, 1764)
    assert np.array_equal(a, b)


def test_pipeline_learns_the_synthetic_signal(sessions):
    data = train_mod.load_dataset(sessions, DET)
    features = HogExtractor(crop_px=DET.crop_px).transform(data.X)
    train_idx, test_idx, _ = train_mod.split_indices(data)

    pipeline = train_mod.build_pipelines()["logreg"]
    pipeline.fit(features[train_idx], data.y[train_idx])
    proba = pipeline.predict_proba(features[test_idx])[:, 1]
    metrics = train_mod.evaluate(proba, data, test_idx, DET)

    # The synthetic earbud is unmissable; this asserts the plumbing, not the model.
    assert metrics["accuracy"] > 0.9
    assert 0.0 <= metrics["abstain_fraction"] <= 1.0
    assert metrics["n_test"] == len(test_idx)
    assert "neutral" in metrics["per_scenario"]


# --- the quality bar -------------------------------------------------------


def metrics_for(**over):
    """A fully-evaluable metrics dict; override individual fields per test."""
    base = {
        "accuracy": 0.97,
        "precision_wearing_confident": 1.0,
        "precision_not_wearing_confident": 1.0,
        "n_confident_wearing": 400,
        "n_confident_not_wearing": 400,
        "abstain_fraction": 0.10,
        "per_scenario": {
            "neutral": {"n": 500, "accuracy": 0.97},
            **{t: {"n": 40, "accuracy": 0.97} for t in train_mod.HARD_NEGATIVE_TAGS},
        },
    }
    base.update(over)
    return base


def test_bar_passes_on_a_good_model():
    failures, skipped = train_mod.check_bar(metrics_for())
    assert failures == []
    assert skipped == []


def test_bar_catches_each_failure_mode():
    failures, _ = train_mod.check_bar(
        metrics_for(
            accuracy=0.80,
            precision_wearing_confident=0.90,
            abstain_fraction=0.60,
            per_scenario={
                "neg_in_hand": {"n": 40, "accuracy": 0.50},
                "neg_on_desk": {"n": 40, "accuracy": 0.99},
                "neg_around_neck": {"n": 40, "accuracy": 0.99},
            },
        )
    )
    joined = " | ".join(failures)
    assert "accuracy" in joined
    assert "precision(wearing" in joined
    assert "abstain" in joined
    assert "neg_in_hand" in joined


def test_hard_negatives_are_scored_individually():
    """A weak hard-negative subset must fail even when overall accuracy is high."""
    failures, _ = train_mod.check_bar(
        metrics_for(
            accuracy=0.99,
            per_scenario={
                "neutral": {"n": 500, "accuracy": 1.0},
                "neg_in_hand": {"n": 40, "accuracy": 0.99},
                "neg_on_desk": {"n": 40, "accuracy": 0.99},
                "neg_around_neck": {"n": 40, "accuracy": 0.60},
            },
        )
    )
    assert len(failures) == 1
    assert "neg_around_neck" in failures[0]


# --- the sample-size guard -------------------------------------------------
#
# Regression: the first pilot reported "precision 0.976 < 0.99" off a single error
# in 42 samples. At that n, 0.99 is unreachable without a perfect score, so the
# "failure" carried no information. Too little data must read as a dataset gap.


def test_small_confident_band_is_not_reported_as_a_failure():
    failures, skipped = train_mod.check_bar(
        metrics_for(precision_wearing_confident=0.976, n_confident_wearing=42)
    )
    assert failures == []
    assert any("precision(wearing" in note and "42" in note for note in skipped)


def test_large_confident_band_still_fails_properly():
    failures, skipped = train_mod.check_bar(
        metrics_for(precision_wearing_confident=0.976, n_confident_wearing=500)
    )
    assert any("precision(wearing" in f for f in failures)
    assert not any("precision(wearing" in s for s in skipped)


def test_empty_confident_band_is_flagged():
    failures, skipped = train_mod.check_bar(
        metrics_for(precision_wearing_confident=None, n_confident_wearing=0)
    )
    assert failures == []
    assert any("no samples landed" in note for note in skipped)


def test_uncaptured_hard_negatives_are_flagged_not_silently_passed():
    """The pilot captured none of these -- that must be loud, not invisible."""
    failures, skipped = train_mod.check_bar(
        metrics_for(per_scenario={"neutral": {"n": 500, "accuracy": 0.98}})
    )
    assert failures == []
    for tag in train_mod.HARD_NEGATIVE_TAGS:
        assert any(tag in note and "not captured" in note for note in skipped)


def test_thin_hard_negative_subset_is_not_a_verdict():
    failures, skipped = train_mod.check_bar(
        metrics_for(
            per_scenario={
                "neutral": {"n": 500, "accuracy": 0.98},
                "neg_in_hand": {"n": 3, "accuracy": 0.33},
                "neg_on_desk": {"n": 40, "accuracy": 0.99},
                "neg_around_neck": {"n": 40, "accuracy": 0.99},
            }
        )
    )
    assert failures == []
    assert any("neg_in_hand" in note and "only 3" in note for note in skipped)


# --- persistence -----------------------------------------------------------


def test_model_roundtrip(sessions, tmp_path):
    data = train_mod.load_dataset(sessions, DET)
    extractor = HogExtractor(crop_px=DET.crop_px)
    features = extractor.transform(data.X)
    pipeline = train_mod.build_pipelines()["logreg"]
    pipeline.fit(features, data.y)

    model = EarClassifier(
        pipeline=pipeline,
        extractor=extractor,
        geometry=geometry_config(DET),
        metrics={},
        meta={},
    )
    path = model.save(tmp_path / "m.joblib")
    reloaded = EarClassifier.load(path, detection=DET)

    assert reloaded.extractor.n_features == extractor.n_features
    np.testing.assert_allclose(reloaded.predict_proba(data.X[:5]), model.predict_proba(data.X[:5]), atol=1e-9)
    assert 0.0 <= reloaded.predict_one(data.X[0]) <= 1.0


def test_geometry_drift_is_fatal(sessions, tmp_path):
    """Retuning crops after training would silently mispredict -- refuse to load."""
    data = train_mod.load_dataset(sessions, DET)
    extractor = HogExtractor(crop_px=DET.crop_px)
    pipeline = train_mod.build_pipelines()["logreg"]
    pipeline.fit(extractor.transform(data.X), data.y)
    path = EarClassifier(
        pipeline=pipeline,
        extractor=extractor,
        geometry=geometry_config(DET),
        metrics={},
        meta={},
    ).save(tmp_path / "m.joblib")

    drifted = DetectionConfig(crop_half_scale=DET.crop_half_scale + 0.05)
    with pytest.raises(ModelMismatch, match="crop_half_scale"):
        EarClassifier.load(path, detection=drifted)

    # Loading without a config to check against is still allowed.
    assert EarClassifier.load(path) is not None


# --- scenario coverage -----------------------------------------------------
#
# Regression: with two sessions covering different scenario lists, the grouped split
# put every hard negative exclusively in test. The model scored 0.42 on neg_in_hand
# purely because it had never seen one, which looked like an unlearnable category.


def test_coverage_counts_training_examples_per_tested_scenario():
    data = train_mod.Dataset(
        X=np.zeros((6, 8, 8), dtype=np.uint8),
        y=np.array([1, 0, 1, 0, 1, 0]),
        groups=np.array(["a", "a", "a", "b", "b", "b"]),
        scenarios=np.array(["neutral", "neutral", "neutral", "neutral", "neg_in_hand", "neg_in_hand"]),
        sides=np.array(["left"] * 6),
        clips=np.array(["a#0", "a#0", "a#1", "b#0", "b#1", "b#1"]),
    )
    coverage = train_mod.scenario_coverage(data, np.array([0, 1, 2]), np.array([3, 4, 5]))
    assert coverage["neutral"]["n_train"] == 3
    assert coverage["neg_in_hand"]["n_train"] == 0


def test_untrained_hard_negative_is_a_dataset_gap_not_a_failure():
    metrics = metrics_for(
        per_scenario={
            "neutral": {"n": 500, "accuracy": 0.98},
            "neg_in_hand": {"n": 38, "accuracy": 0.421},
            "neg_on_desk": {"n": 40, "accuracy": 0.99},
            "neg_around_neck": {"n": 40, "accuracy": 0.99},
        }
    )
    coverage = {
        "neg_in_hand": {"n_train": 0},
        "neg_on_desk": {"n_train": 200},
        "neg_around_neck": {"n_train": 200},
    }
    failures, skipped = train_mod.check_bar(metrics, coverage)
    assert not any("neg_in_hand" in f for f in failures)
    assert any("neg_in_hand" in s and "measures the split" in s for s in skipped)


def test_trained_hard_negative_that_scores_badly_still_fails():
    """The gap guard must not become a blanket excuse for a genuinely bad model."""
    metrics = metrics_for(
        per_scenario={
            "neutral": {"n": 500, "accuracy": 0.98},
            "neg_in_hand": {"n": 38, "accuracy": 0.42},
            "neg_on_desk": {"n": 40, "accuracy": 0.99},
            "neg_around_neck": {"n": 40, "accuracy": 0.99},
        }
    )
    coverage = {t: {"n_train": 200} for t in train_mod.HARD_NEGATIVE_TAGS}
    failures, _ = train_mod.check_bar(metrics, coverage)
    assert any("neg_in_hand" in f for f in failures)


# --- background shortcut probe ---------------------------------------------
#
# Regression: the first three real sessions produced a model that scored 0.725
# cross-session while classifying almost as well with the ear deleted. WEARING and
# NOT_WEARING were recorded as separate blocks of time, so posture and background
# correlated with the label and the model learned those instead of the earbud.


def _probe_data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([i % 2 for i in range(n)])
    groups = np.array(["a" if i < n // 2 else "b" for i in range(n)])
    X = rng.integers(90, 140, (n, 32, 32), dtype=np.uint8)
    return X, y, groups


def _dataset(X, y, groups):
    return train_mod.Dataset(
        X=X,
        y=y,
        groups=groups,
        scenarios=np.array(["neutral"] * len(y)),
        sides=np.array(["left"] * len(y)),
        clips=np.array([f"{g}#{i // 4}" for i, g in enumerate(groups)]),
    )


def test_probe_flags_a_label_correlated_background():
    """Signal placed only in the border must be caught."""
    X, y, groups = _probe_data()
    for i, label in enumerate(y):
        if label:
            X[i, :6, :] = 255  # a bright band in the border, never near the centre
    data = _dataset(X, y, groups)
    ex = HogExtractor(crop_px=32)
    tr = np.flatnonzero(groups == "a")
    te = np.flatnonzero(groups == "b")

    probe = train_mod.shortcut_probe(data, ex.transform, tr, te)
    assert probe["leaks"] is True
    assert probe["leak_strength"] > 0.5


def test_probe_passes_when_the_signal_is_in_the_ear_region():
    X, y, groups = _probe_data(seed=3)
    for i, label in enumerate(y):
        if label:
            X[i, 12:20, 12:20] = 255  # centre only, where the ear lives
    data = _dataset(X, y, groups)
    ex = HogExtractor(crop_px=32)
    probe = train_mod.shortcut_probe(
        data, ex.transform, np.flatnonzero(groups == "a"), np.flatnonzero(groups == "b")
    )
    assert probe["leaks"] is False


def test_probe_reports_chance_baseline():
    X, y, groups = _probe_data()
    data = _dataset(X, y, groups)
    probe = train_mod.shortcut_probe(
        data, HogExtractor(crop_px=32).transform, np.flatnonzero(groups == "a"), np.flatnonzero(groups == "b")
    )
    assert probe["majority_baseline"] == pytest.approx(0.5, abs=0.05)
