"""`earsonar train` -- fit the ear classifier and report honestly."""

from __future__ import annotations

import json
import time

from .. import config as config_mod
from .. import paths
from ..classifier import train as train_mod
from ..classifier.features import HogExtractor
from ..classifier.model import EarClassifier, geometry_config


def _fmt(value, spec=".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def main(argv=None, *, force: bool = False, seed: int = 0) -> int:
    cfg = config_mod.load()
    det = cfg.detection
    paths.ensure_dirs()

    print("loading sessions...")
    data = train_mod.load_dataset(paths.sessions_dir(), det)
    print(f"  {data.summary()}")
    for side in ("left", "right"):
        mask = data.sides == side
        print(f"  {side:5}: {int(mask.sum())} crops")

    if len(set(data.y.tolist())) < 2:
        print("\nERROR: only one class present. Capture both wearing and not_wearing.")
        return 2

    extractor = HogExtractor(crop_px=det.crop_px)
    print(f"\nextracting {extractor.name} features ({extractor.n_features}-d)...")
    features = extractor.transform(data.X)

    train_idx, test_idx, grouped = train_mod.split_indices(data, seed=seed)
    print(f"  train {len(train_idx)} / test {len(test_idx)}")
    if grouped:
        print("  split: by session (held-out sessions were never seen in training)")
    else:
        print(
            "\n  !! WARNING: only one capture session, so the split is random, not by session.\n"
            "     Consecutive webcam frames are near-identical, so near-duplicates land on\n"
            "     both sides and this accuracy is INFLATED. Treat it as a floor test only:\n"
            "     failing here means the approach does not work; passing does not mean it does.\n"
            "     Capture on a second day to get a number that predicts real behaviour."
        )

    best = None
    print("\nfitting...")
    for name, pipeline in train_mod.build_pipelines().items():
        t0 = time.perf_counter()
        pipeline.fit(features[train_idx], data.y[train_idx])
        proba = pipeline.predict_proba(features[test_idx])[:, 1]
        metrics = train_mod.evaluate(proba, data, test_idx, det)
        elapsed = time.perf_counter() - t0
        print(
            f"  {name:7} acc {metrics['accuracy']:.3f}  auc {_fmt(metrics['roc_auc'])}"
            f"  abstain {metrics['abstain_fraction']:.2f}  ({elapsed:.1f}s)"
        )
        if best is None or metrics["accuracy"] > best[2]["accuracy"]:
            best = (name, pipeline, metrics, proba)

    name, pipeline, metrics, proba = best
    print(f"\nbest: {name}")
    print(f"  accuracy                      {metrics['accuracy']:.3f}")
    print(f"  roc_auc                       {_fmt(metrics['roc_auc'])}")
    print(f"  precision(wearing|confident)  {_fmt(metrics['precision_wearing_confident'])}")
    print(f"  precision(not_wear|confident) {_fmt(metrics['precision_not_wearing_confident'])}")
    print(f"  abstain fraction              {metrics['abstain_fraction']:.3f}")
    tn, fp, fn, tp = (v for row in metrics["confusion_matrix"] for v in row)
    print(f"  confusion  TN {tn}  FP {fp}  FN {fn}  TP {tp}")

    print("\n  per side:")
    for side, stats in sorted(metrics.get("per_side", {}).items()):
        print(f"    {side:18} n={stats['n']:4}  acc {stats['accuracy']:.3f}")

    print("\n  per scenario:")
    for tag, stats in sorted(metrics["per_scenario"].items()):
        flag = "  <-- hard negative" if tag in train_mod.HARD_NEGATIVE_TAGS else ""
        print(f"    {tag:18} n={stats['n']:4}  acc {stats['accuracy']:.3f}{flag}")

    montage = train_mod.worst_crops_montage(data, test_idx, proba, paths.models_dir() / "worst_crops.png")
    if montage:
        print(f"\n  worst-scoring crops: {montage}")

    probe = train_mod.shortcut_probe(data, extractor.transform, train_idx, test_idx)
    print("\n  background shortcut probe:")
    print(f"    full crop        {probe['full']:.3f}")
    print(f"    ear blanked out  {probe['ear_blanked']:.3f}   (chance {probe['majority_baseline']:.3f})")
    print(
        f"    background leak  {probe['leak_strength']:.0%} of the model's above-chance "
        "skill survives deleting the ear"
    )
    if probe["leaks"]:
        print(
            "\n  !! THE MODEL IS LARGELY NOT LOOKING AT THE EAR.\n"
            "     Deleting the ear barely changes the score, so it is classifying on\n"
            "     background, head position or framing. That will not survive a change\n"
            "     of pose or scene, and it is why hard negatives fail: buds-in-hand has\n"
            "     the same background as wearing.\n"
            "     Cause: recording WEARING and NOT_WEARING as separate blocks of time,\n"
            "     which lets everything else in frame correlate with the label.\n"
            "     Fix: alternate the two classes every few seconds WITHOUT otherwise\n"
            "     moving -- same posture, same framing, same background."
        )

    coverage = train_mod.scenario_coverage(data, train_idx, test_idx)
    starved = {
        tag: c["n_train"] for tag, c in coverage.items() if c["n_train"] < train_mod.MIN_TRAIN_PER_SCENARIO
    }
    if starved:
        print("\n  !! SPLIT PROBLEM: scenarios tested but barely/never trained on:")
        for tag, n in sorted(starved.items()):
            print(f"       {tag:18} {n} training examples")
        print(
            "     Their scores measure the split, not the model. This happens when a\n"
            "     capture session covers scenarios the others do not. Fix it by making\n"
            "     every session cover the same scenario list."
        )

    failures, skipped = train_mod.check_bar(metrics, coverage)
    report = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": name,
        "session_grouped_split": grouped,
        "n_samples": len(data),
        "n_sessions": data.n_sessions,
        "metrics": metrics,
        "bar": train_mod.BAR,
        "failures": failures,
        "not_evaluated": skipped,
        "shortcut_probe": probe,
    }
    if probe["leaks"]:
        # A model that ignores the ear must never be saved, whatever it scores.
        failures.insert(0, "background shortcut: the model classifies without the ear")
    (paths.models_dir()).mkdir(parents=True, exist_ok=True)
    (paths.models_dir() / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if skipped:
        print("\nNOT ENOUGH DATA TO JUDGE (dataset gaps, not model defects):")
        for note in skipped:
            print(f"  - {note}")

    if failures:
        print("\nBAR NOT MET:")
        for failure in failures:
            print(f"  - {failure}")
        if not force:
            print("\nModel NOT saved. Fix the gaps above, or re-run with --force to save anyway.")
            print("Escalation order: more data on the failing subsets -> larger crop_px (96)")
            print("or retuned HOG -> ONNX MobileNet embeddings.")
            return 1
        print("\n--force given: saving despite unmet bar.")
    elif skipped:
        print("\nEvery criterion that COULD be judged was met, but the ones above could not be.")
        print("Capture the missing cases before trusting this model.")
    else:
        print("\nBAR MET.")

    model = EarClassifier(
        pipeline=pipeline,
        extractor=extractor,
        geometry=geometry_config(det),
        metrics=metrics,
        meta={
            "model": name,
            "trained_at": report["trained_at"],
            "n_samples": len(data),
            "n_sessions": data.n_sessions,
            "session_grouped_split": grouped,
        },
    )
    print(f"saved: {model.save()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
