# earsonar

Automatically switches **SteelSeries GG Sonar**'s audio output based on whether your
IEMs are actually in your ears — seen through the webcam.

Wearing them → audio goes to the 3.5 mm dongle. Took them out → audio goes to the
Bluetooth speaker. No hotkey, no clicking through the Sonar UI.

> This replaces the earlier hand-tracking cursor prototype that lived in this repo.
> That code is preserved in git history (through commit `1c17152`).

## Why it works this way

The Truthear Pure is a **fully passive** IEM — 1DD+3BA, 13.8 Ω, detachable 2-pin
cable, no microphone, no electronics of any kind. Nothing reports whether it is in
your ear. And because the dongle stays permanently plugged into USB-C, Windows sees
**no state change at all** when you take the buds out.

So there is no device, driver, or API to query. The wearing state cannot be *read* —
only *inferred*. That is why this is a computer-vision project: the webcam is the
only sensor that can answer the question.

Sonar itself is the easy half. It runs an undocumented local REST API on loopback
with no authentication, and switching output is four HTTP PUTs. See
[docs/SONAR_API.md](docs/SONAR_API.md).

## How it works

```
webcam ─► FaceLandmarker ─► ear-crop geometry ─► classifier ─► state machine ─► Sonar REST
          (478 landmarks     (roll-corrected,     (HOG + SVM,   (hysteresis,     (4x PUT)
           + head pose)       scale-normalised)    per ear)      cooldown)
```

1. **Landmarks.** MediaPipe `FaceLandmarker` in VIDEO mode gives 478 points plus a
   4×4 head-pose matrix (~8 ms/frame).
2. **Geometry.** The face mesh does not cover the pinna, so ear crops are
   *constructed* from it: anchored at the tragion, offset outward, sized relative to
   face height, and roll-corrected so every crop comes out upright and scale-normalised.
   Left crops are mirrored so one classifier serves both ears.
3. **Classification.** HOG features + a calibrated linear SVM, trained on a few
   hundred frames you capture yourself. Small, fast, and lighting-robust — which
   matters more than raw capacity when the camera, desk, and subject never change.
4. **Decision.** The part that determines whether this is pleasant or maddening.
   Time-based confirmation windows, asymmetric thresholds, a hard cooldown, and an
   `UNKNOWN` state that **holds** rather than switching.

### Three rules that carry most of the value

- **`UNKNOWN` never switches.** No face, camera busy, or low confidence → the last
  state holds indefinitely. Walking away from your desk must not move your audio.
- **Asymmetric confirmation.** Switching *to the speaker* is the loud, socially
  costly mistake, so it needs 5 s of evidence; switching to the IEMs needs 2.5 s.
- **Don't fight the user.** If you change the output yourself in Sonar, earsonar
  detects the drift and backs off for 30 minutes.

## Requirements

- Windows, SteelSeries GG with Sonar in **classic** mode
- Python ≥ 3.12 (verified on 3.14) and [uv](https://docs.astral.sh/uv/)
- A webcam that can see your ears

## Setup

```bash
uv venv && uv sync --extra dev
```

Then check that everything the app needs is actually present:

```bash
uv run earsonar doctor
```

Copy `config.example.toml` to `%LOCALAPPDATA%\earsonar\config.toml` and set
`iem_name` / `speaker_name` to substrings of your own device names. The defaults
match the machine this was built on.

## Usage

```bash
uv run earsonar status              # current routing + target availability
uv run earsonar switch --to iem     # switch now
uv run earsonar capture             # record labelled training frames
uv run earsonar train               # fit the classifier, report held-out accuracy
```

### Training your own model

The classifier is per-person and per-setup, so it must be trained on your data.
`earsonar capture` walks you through a scenario checklist; hold `w` while wearing
the IEMs and `n` while not.

What actually determines whether it works:

- **Capture across at least two different days.** Same-day data hides lighting
  brittleness, and training accuracy on it is meaningless.
- **Get the hard negatives.** Buds in your hand near your face, on the desk in
  frame, and hanging around your neck by the cable. Without these the model learns
  "are the earbuds visible anywhere" instead of "are they in the ear."
- Aim for ~300 frames per class, per ear.

`train` groups the split by *session*, or by *clip* (one continuous hold of a single
label) when there is only one session. Consecutive webcam frames are nearly identical,
so a random split measures memorisation: on one guided session it read 0.994 accuracy
where the clip-grouped split read 0.947. Metrics pool out-of-fold predictions, so every
frame is scored by a model that never saw its clip.

Result on one guided session (86 clips): accuracy 0.946, ROC-AUC 0.985, 6 % abstained.
A shortcut probe that blanks the ear drops accuracy from 0.947 to 0.621, so the model
is looking at the ear rather than the background.

## Project status

| Stage | State |
|---|---|
| Environment, deps, camera | done |
| Sonar client + REST switching | done, verified live |
| Ear-crop geometry | done, tuned against live frames |
| Capture tool | done (guided capture, resumable) |
| Classifier + training | done (HOG + logistic regression / calibrated SVM, clip-grouped evaluation) |
| Decision state machine | not yet built |
| Tray app | not yet built |

## Known limitations

- **Only one ear is usually usable.** With hair covering one side and a typical
  seating angle, the far ear's crop is often unreliable. Single-ear operation is
  supported, with a widened confidence band.
- **Webcam contention.** If a video call takes the camera exclusively, detection
  stops and the current output holds — which is precisely when you'd want it working.
- **Bluetooth sleep.** If the speaker has powered down it is absent from Sonar's
  device list, so the switch is queued rather than applied.
- **Streamer mode** is unsupported; earsonar detects it and changes nothing.
