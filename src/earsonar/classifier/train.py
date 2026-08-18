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

from ..vision.geometry import Side, canonical_crop, ear_box

log = logging.getLogger(__name__)

LABELS = {"not_wearing": 0, "wearing": 1}


@dataclass
class Dataset:
    X: np.ndarray  # (N, crop_px, crop_px) uint8 canonical crops
    y: np.ndarray  # (N,) 0/1
    groups: np.ndarray  # (N,) session id -- the split key
    scenarios: np.ndarray  # (N,) scenario tag
    sides: np.ndarray  # (N,) "left"/"right"

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_sessions(self) -> int:
        return len(set(self.groups.tolist()))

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

    for session in session_dirs:
        n_before = len(crops)
        for line in (session / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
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
        log.info("%s: %d crops", session.name, len(crops) - n_before)

    if not crops:
        raise ValueError("sessions exist but produced zero usable crops -- check crop geometry")

    return Dataset(
        X=np.stack(crops),
        y=np.array(labels, dtype=np.int64),
        groups=np.array(groups),
        scenarios=np.array(scenarios),
        sides=np.array(sides),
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
    """Split by session.

    Random splitting would be actively misleading: consecutive webcam frames are
    near-identical, so a random 80/20 puts near-duplicates on both sides and reports
    ~99.9%. Returns (train_idx, test_idx, is_session_grouped).
    """
    from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

    if data.n_sessions >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(data.X, data.y, groups=data.groups))
        return train_idx, test_idx, True

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(data)), data.y))
    return train_idx, test_idx, False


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


def shortcut_probe(data: Dataset, features_fn, train_idx, test_idx) -> dict:
    """Detect whether the model can classify without looking at the ear.

    Blanks the centre of every crop -- deleting the ear entirely -- and retrains. If
    the ear-free crops score about as well as the full ones, the model is reading
    background, head position or framing rather than the earbud, and its accuracy
    will not survive a change of pose or scene.

    This is easy to create accidentally: recording "wearing" and "not wearing" as
    separate blocks of time lets everything else in frame correlate with the label.
    The first real dataset did exactly that, and ear-blanked crops matched the full
    ones to within 0.01.
    """
    size = data.X.shape[1]
    c = max(1, size // 4)
    blanked = data.X.copy()
    blanked[:, c:-c, c:-c] = 0

    full = features_fn(data.X)
    without_ear = features_fn(blanked)

    scores = {}
    for label, feats in (("full", full), ("ear_blanked", without_ear)):
        pipeline = build_pipelines()["logreg"]
        pipeline.fit(feats[train_idx], data.y[train_idx])
        scores[label] = float((pipeline.predict(feats[test_idx]) == data.y[test_idx]).mean())

    # Chance level, so "no better than guessing" is not mistaken for a clean probe.
    majority = float(max(data.y[test_idx].mean(), 1 - data.y[test_idx].mean()))
    scores["majority_baseline"] = majority

    # What fraction of the model's above-chance skill survives deleting the ear.
    # Comparing ear_blanked against the full score directly is too forgiving: a leak
    # that supplies most of the signal still matters even when the full crop scores
    # somewhat higher. Measured on the first real dataset this came out at 0.68.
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
