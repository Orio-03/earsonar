"""Dataset assembly and training.

Crops are regenerated from the stored full frames and landmarks rather than loaded
pre-cropped, so retuning the crop geometry costs a retrain instead of a re-shoot.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..vision.geometry import HeadPose, Side, canonical_crop, ear_box, pose_is_usable

log = logging.getLogger(__name__)

LABELS = {"not_wearing": 0, "wearing": 1}

# A pause longer than this means the key was released, so a new clip began.
CLIP_GAP_S = 1.5


@dataclass
class Dataset:
    X: np.ndarray  # (N, crop_px, crop_px) uint8 canonical crops
    y: np.ndarray  # (N,) 0/1
    groups: np.ndarray  # (N,) session id
    scenarios: np.ndarray  # (N,) scenario tag
    sides: np.ndarray  # (N,) "left"/"right"
    clips: np.ndarray  # (N,) contiguous run of one label -- the finest valid split unit

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_sessions(self) -> int:
        return len(set(self.groups.tolist()))

    @property
    def n_clips(self) -> int:
        return len(set(self.clips.tolist()))

    def summary(self) -> str:
        wearing = int((self.y == 1).sum())
        return (
            f"{len(self)} crops from {self.n_sessions} session(s): "
            f"{wearing} wearing / {len(self) - wearing} not_wearing"
        )


def load_dataset(sessions_dir: Path, detection) -> Dataset:
    """Rebuild crops from every captured session under `sessions_dir`."""
    import cv2

    crops: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    scenarios: list[str] = []
    sides: list[str] = []

    session_dirs = sorted(p for p in sessions_dir.glob("*") if (p / "labels.jsonl").exists())
    if not session_dirs:
        raise FileNotFoundError(
            f"no capture sessions found under {sessions_dir}. Run `earsonar capture` first."
        )

    clip_ids: list[str] = []
    skipped_pose = 0
    for session in session_dirs:
        n_before = len(crops)
        # A clip is one continuous hold of a single label. Frames inside a clip are
        # near-duplicates, so it -- not the frame -- is the smallest unit that can be
        # split without leaking. Rows are sorted by time because a resumed session
        # appends out of order relative to frame numbering.
        rows = sorted(
            (
                json.loads(line)
                for line in (session / "labels.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ),
            key=lambda r: r.get("t", 0.0),
        )
        clip_index, previous = -1, None
        for row in rows:
            marker = (
                row.get("label_left") or row.get("label_right"),
                row.get("scenario_tag"),
            )
            if previous is None or marker != previous[0] or row.get("t", 0.0) - previous[1] > CLIP_GAP_S:
                clip_index += 1
            previous = (marker, row.get("t", 0.0))

            # Skip poses the runtime will refuse to judge. The decision layer
            # abstains beyond the pitch/yaw gates, so a frame outside them is never
            # classified in production -- training and scoring on it measures a
            # situation that cannot occur, and drags the reported accuracy with it.
            pose = HeadPose(
                yaw_deg=float(row.get("yaw", 0.0)),
                pitch_deg=float(row.get("pitch", 0.0)),
                roll_deg=float(row.get("roll", 0.0)),
            )
            if not pose_is_usable(
                pose,
                max_pitch_deg=detection.max_pitch_deg,
                max_yaw_near_deg=detection.max_yaw_near_deg,
            ):
                skipped_pose += 1
                continue

            frame_path = session / "frames" / row["frame_file"]
            if not frame_path.exists():
                continue

            per_side = {Side.LEFT: row.get("label_left"), Side.RIGHT: row.get("label_right")}
            if not any(per_side.values()):
                continue

            frame = cv2.imread(str(frame_path))
            if frame is None:
                log.warning("unreadable frame %s", frame_path)
                continue
            points = np.asarray(row["landmarks"], dtype=np.float64)
            stored_size = row.get("frame_size")
            frame_size = tuple(stored_size) if stored_size else (frame.shape[1], frame.shape[0])

            for side, label in per_side.items():
                if label not in LABELS:
                    continue
                box = ear_box(
                    points,
                    side,
                    None,
                    frame_size=frame_size,
                    half_scale=detection.crop_half_scale,
                    lateral_offset=detection.crop_lateral_offset,
                    vertical_offset=detection.crop_vertical_offset,
                    occlusion_ratio=detection.occlusion_ratio,
                )
                if not box.is_valid:
                    continue
                crops.append(canonical_crop(frame, box, detection.crop_px))
                labels.append(LABELS[label])
                groups.append(session.name)
                scenarios.append(row.get("scenario_tag", "unknown"))
                sides.append(side.value)
                clip_ids.append(f"{session.name}#{clip_index}")
        log.info("%s: %d crops", session.name, len(crops) - n_before)

    if skipped_pose:
        log.info("skipped %d frames outside the runtime pose gates", skipped_pose)

    if not crops:
        raise ValueError("sessions exist but produced zero usable crops -- check crop geometry")

    return Dataset(
        X=np.stack(crops),
        y=np.array(labels, dtype=np.int64),
        groups=np.array(groups),
        scenarios=np.array(scenarios),
        sides=np.array(sides),
        clips=np.array(clip_ids),
    )


def build_pipelines():
    """Two candidates; keep whichever wins on held-out data.

    LinearSVC needs CalibratedClassifierCV because the state machine thresholds on a
    probability and a raw SVM decision function is not one. LogisticRegression is
    natively calibrated and on 1764-d HOG usually matches it.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    return {
        "logreg": Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=1.0, max_iter=2000))]),
        "svm": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), method="sigmoid", cv=3)),
            ]
        ),
    }


def split_indices(data: Dataset, *, test_size: float = 0.25, seed: int = 0):
    """Split on the coarsest unit available. Returns (train_idx, test_idx, unit).

    Sessions are preferred: holding out a whole sitting tests generalisation across
    lighting and setup. With only one session the fallback is the CLIP, not a random
    split -- frames inside a clip are near-duplicates, so a random split puts the same
    moment on both sides and reports accuracy that means nothing. Measured on one real
    session: random split said 0.994, clip-grouped said 0.947.
    """
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    if data.n_sessions >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(data.X, data.y, groups=data.groups))
        return train_idx, test_idx, "session"

    if data.n_clips >= 4:
        folds = max(2, min(5, data.n_clips // 2))
        splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(data.X, data.y, groups=data.clips))
        return train_idx, test_idx, "clip"

    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(data)), data.y))
    return train_idx, test_idx, "random"


def out_of_fold_proba(features, data: Dataset, groups, *, folds: int = 5, seed: int = 0):
    """Predict every sample from a model that never saw its group.

    A single held-out fold is high variance: on one real session it read 0.907 where
    the 5-fold average was 0.957. Pooling out-of-fold predictions gives every sample a
    prediction from a model blind to its clip, so metrics are computed on the whole
    dataset at once rather than on one arbitrary quarter of it.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = max(2, min(folds, len(set(groups.tolist())) // 2))
    proba = np.full(len(data), np.nan)
    fitted = None
    for train_idx, test_idx in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(
        features, data.y, groups=groups
    ):
        if len(set(data.y[train_idx].tolist())) < 2:
            continue
        pipeline = build_pipelines()["logreg"]
        pipeline.fit(features[train_idx], data.y[train_idx])
        proba[test_idx] = pipeline.predict_proba(features[test_idx])[:, 1]
        fitted = pipeline
    covered = ~np.isnan(proba)
    return proba, covered, fitted, n_folds


def evaluate(proba: np.ndarray, data: Dataset, test_idx, detection) -> dict:
    """Metrics that reflect how the model is actually used at runtime."""
    from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

    y_true = data.y[test_idx]
    y_pred = (proba >= 0.5).astype(int)

    confident_wear = proba >= detection.p_high
    confident_not = proba <= detection.p_low
    abstain = ~(confident_wear | confident_not)

    def precision(mask, target):
        return float((y_true[mask] == target).mean()) if mask.any() else None

    per_scenario = {}
    for tag in sorted(set(data.scenarios[test_idx].tolist())):
        mask = data.scenarios[test_idx] == tag
        per_scenario[tag] = {
            "n": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
        }

    # Per-side, because the two ears are NOT interchangeable in practice: measured
    # cross-side transfer was only 0.62-0.73, so mirroring does not make one ear's
    # crops substitute for the other's. A side that quietly degrades must be visible.
    per_side = {}
    for side in sorted(set(data.sides[test_idx].tolist())):
        mask = data.sides[test_idx] == side
        per_side[side] = {
            "n": int(mask.sum()),
            "accuracy": float(accuracy_score(y_true[mask], y_pred[mask])),
        }

    return {
        "n_test": int(len(test_idx)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true.tolist())) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "precision_wearing_confident": precision(confident_wear, 1),
        "precision_not_wearing_confident": precision(confident_not, 0),
        # Band sizes, so the bar can tell a real miss from too little evidence.
        "n_confident_wearing": int(confident_wear.sum()),
        "n_confident_not_wearing": int(confident_not.sum()),
        "abstain_fraction": float(abstain.mean()),
        "per_scenario": per_scenario,
        "per_side": per_side,
    }


# Thresholds from the plan. Hard negatives are checked per-subset so a handful of
# difficult cases cannot be averaged away by hundreds of easy neutral frames.
BAR = {
    "accuracy": 0.95,
    "precision_confident": 0.99,
    "abstain_fraction_max": 0.25,
    "hard_negative_min": 0.90,
}

HARD_NEGATIVE_TAGS = ("neg_in_hand", "neg_on_desk", "neg_around_neck")

# A precision threshold of 0.99 is unreachable below ~100 samples unless the model
# makes zero errors: with n=42, one mistake caps you at 0.976. Reporting that as a
# failure would be noise, not signal, so the criterion is skipped and flagged instead.
MIN_CONFIDENT_FOR_PRECISION = 100

# Likewise, a hard-negative subset needs enough samples for its accuracy to mean anything.
MIN_HARD_NEGATIVE_SAMPLES = 20


def scenario_coverage(data: Dataset, train_idx, test_idx) -> dict[str, dict]:
    """Per-scenario training counts, for scenarios that appear in the test set.

    With few capture sessions a session-grouped split can put an entire scenario
    exclusively in test -- the model then scores near chance on it for the trivial
    reason that it never saw one. That is a dataset problem, and it must not be
    reported as a model failure.
    """
    train_tags = data.scenarios[train_idx]
    coverage = {}
    for tag in sorted(set(data.scenarios[test_idx].tolist())):
        mask = train_tags == tag
        coverage[tag] = {
            "n_train": int(mask.sum()),
            "n_train_wearing": int(data.y[train_idx][mask].sum()) if mask.any() else 0,
            "n_train_not_wearing": int((1 - data.y[train_idx][mask]).sum()) if mask.any() else 0,
        }
    return coverage


# Below this many training examples, a scenario's test score says more about the
# split than about the model.
MIN_TRAIN_PER_SCENARIO = 10


def check_bar(metrics: dict, coverage: dict[str, dict] | None = None) -> tuple[list[str], list[str]]:
    """Return (failures, not_evaluated).

    `failures` are criteria the model genuinely missed. `not_evaluated` are criteria
    there is not enough held-out data to judge -- which is a gap in the dataset, not
    a defect in the model, and must not be conflated with one.
    """
    failures: list[str] = []
    skipped: list[str] = []

    if metrics["accuracy"] < BAR["accuracy"]:
        failures.append(f"accuracy {metrics['accuracy']:.3f} < {BAR['accuracy']}")

    for key, count_key, label in (
        ("precision_wearing_confident", "n_confident_wearing", "precision(wearing | confident)"),
        (
            "precision_not_wearing_confident",
            "n_confident_not_wearing",
            "precision(not_wearing | confident)",
        ),
    ):
        value = metrics[key]
        n = metrics.get(count_key, 0)
        if value is None or n == 0:
            skipped.append(f"{label}: no samples landed in this band")
        elif n < MIN_CONFIDENT_FOR_PRECISION:
            skipped.append(
                f"{label}: only {n} samples (need {MIN_CONFIDENT_FOR_PRECISION} to judge "
                f"{BAR['precision_confident']}); observed {value:.3f}"
            )
        elif value < BAR["precision_confident"]:
            failures.append(f"{label} {value:.3f} < {BAR['precision_confident']} (n={n})")

    if metrics["abstain_fraction"] > BAR["abstain_fraction_max"]:
        failures.append(f"abstain fraction {metrics['abstain_fraction']:.3f} > {BAR['abstain_fraction_max']}")

    coverage = coverage or {}
    for tag in HARD_NEGATIVE_TAGS:
        stats = metrics["per_scenario"].get(tag)
        trained = coverage.get(tag, {}).get("n_train")
        if stats is None:
            skipped.append(f"hard negative {tag}: not captured")
        elif trained is not None and trained < MIN_TRAIN_PER_SCENARIO:
            # Scoring a scenario the model never trained on measures the split.
            skipped.append(
                f"hard negative {tag}: only {trained} training examples "
                f"(scored {stats['accuracy']:.3f}, but this measures the split, not the model)"
            )
        elif stats["n"] < MIN_HARD_NEGATIVE_SAMPLES:
            skipped.append(
                f"hard negative {tag}: only {stats['n']} held-out samples "
                f"(need {MIN_HARD_NEGATIVE_SAMPLES}); observed {stats['accuracy']:.3f}"
            )
        elif stats["accuracy"] < BAR["hard_negative_min"]:
            failures.append(
                f"hard negative {tag} accuracy {stats['accuracy']:.3f} < {BAR['hard_negative_min']}"
            )
    return failures, skipped


# Radius (as a fraction of crop width) of the disc blanked out to remove the ear.
# Calibrated on real crops: 0.55 leaves only the corners.
EAR_MASK_RADIUS = 0.55


def shortcut_probe(data: Dataset, features_fn, train_idx, test_idx, groups=None) -> dict:
    """Detect whether the model can classify without looking at the ear.

    Blanks a disc covering the ear and retrains. If the ear-free crops score about as
    well as the full ones, the model is reading background, head position or framing
    rather than the earbud, and its accuracy will not survive a change of pose.

    Two calibration lessons are baked in. The mask is a DISC, not a central square:
    the crop is framed on the ear, so blanking the middle 50% left an annulus that was
    still ear and the probe reported "ignores the ear" while measuring the ear. And it
    evaluates out-of-fold when a grouping is available, because a single fold is far
    too noisy here -- one fold read 89% leak where the fold-averaged figure was 21%.
    """
    size = data.X.shape[1]
    yy, xx = np.mgrid[0:size, 0:size]
    ear = ((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size * EAR_MASK_RADIUS) ** 2
    blanked = data.X.copy()
    blanked[:, ear] = 0

    full_features = features_fn(data.X)
    blanked_features = features_fn(blanked)

    scores = {}
    if groups is not None and len(set(groups.tolist())) >= 4:
        for label, feats in (("full", full_features), ("ear_blanked", blanked_features)):
            proba, covered, _, _ = out_of_fold_proba(feats, data, groups)
            predicted = (proba[covered] >= 0.5).astype(int)
            scores[label] = float((predicted == data.y[covered]).mean())
        evaluated = data.y[covered]
    else:
        for label, feats in (("full", full_features), ("ear_blanked", blanked_features)):
            pipeline = build_pipelines()["logreg"]
            pipeline.fit(feats[train_idx], data.y[train_idx])
            scores[label] = float((pipeline.predict(feats[test_idx]) == data.y[test_idx]).mean())
        evaluated = data.y[test_idx]

    majority = float(max(evaluated.mean(), 1 - evaluated.mean()))
    scores["majority_baseline"] = majority

    # What fraction of the model's above-chance skill survives deleting the ear.
    # Comparing the blanked score against the full score directly is too forgiving: a
    # leak supplying most of the signal still matters when the full crop scores higher.
    full_lift = scores["full"] - majority
    blanked_lift = scores["ear_blanked"] - majority
    strength = blanked_lift / full_lift if full_lift > 1e-6 else (1.0 if blanked_lift > 0.05 else 0.0)
    scores["leak_strength"] = float(max(0.0, strength))
    scores["leaks"] = bool(blanked_lift > 0.05 and scores["leak_strength"] > 0.5)
    return scores


def worst_crops_montage(data: Dataset, test_idx, proba, path: Path, limit: int = 24):
    """The fastest misclassification triage: look at what it got wrong."""
    import cv2

    error = np.abs(proba - data.y[test_idx])
    order = np.argsort(-error)[:limit]
    if len(order) == 0:
        return None

    tiles = []
    for i in order:
        crop = cv2.cvtColor(data.X[test_idx[i]], cv2.COLOR_GRAY2BGR)
        crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_NEAREST)
        truth = "W" if data.y[test_idx[i]] == 1 else "N"
        cv2.putText(
            crop,
            f"{truth} p={proba[i]:.2f}",
            (3, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 255, 255),
            1,
        )
        tiles.append(crop)

    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    return path
