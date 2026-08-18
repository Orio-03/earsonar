"""Labelled dataset capture.

Two decisions here matter more than they look:

1. Recording happens at ~4 fps while a key is held, not at full frame rate. Fifteen
   seconds of holding a key should yield ~60 usable frames, not 450 near-duplicates
   that inflate the dataset without adding information.

2. Full frames are saved alongside a landmark/pose sidecar, not just the crops. Crop
   geometry will be retuned at least once; storing frames means `train` regenerates
   crops instantly instead of demanding a re-shoot.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .. import config as config_mod
from .. import paths
from ..vision.camera import CameraSource
from ..vision.geometry import Side, box_corners, canonical_crop, ear_box, pose_is_usable
from ..vision.landmarks import FaceTracker

RECORD_FPS = 4.0

# Coverage checklist. Balanced counts across these matter far more than raw volume,
# and the hard negatives are what decide whether the classifier is usable at all.
# head_down was dropped: its crops are near-black with wildly variable exposure
# (mean 96, std 89) and scored exactly 0.500 -- chance -- while dragging overall
# accuracy from 0.984 to 0.957. The runtime pose gate abstains beyond 30 degrees of
# pitch anyway, so there is nothing to gain from training on a pose it will refuse
# to judge.
SCENARIOS = [
    ("neutral", "Look at the screen normally"),
    ("head_left_20", "Turn head slightly left"),
    ("head_left_45", "Turn head well left"),
    ("head_right_20", "Turn head slightly right"),
    ("head_right_45", "Turn head well right"),
    ("lean_back", "Lean back in the chair"),
    ("hair_tucked", "Hair tucked behind ears"),
    ("hair_loose", "Hair loose over ears"),
    ("lighting_alt", "Change the lighting (lamp on/off, blinds)"),
    # Hard negatives -- only meaningful for the NOT_WEARING class.
    ("neg_in_hand", "NOT WEARING: hold the buds in your hand near your face"),
    ("neg_on_desk", "NOT WEARING: buds on the desk, visible in frame"),
    ("neg_around_neck", "NOT WEARING: buds hanging around your neck by the cable"),
]

# A "neg_*" scenario means the buds are out of the ears by definition, so a WEARING
# label there is a contradiction -- it teaches the model the opposite of the point.
# The first real capture produced 34 such crops from holding `w` without switching
# the scenario back, so recording them is blocked rather than merely discouraged.
NEGATIVE_ONLY_PREFIX = "neg_"

FONT = cv2.FONT_HERSHEY_SIMPLEX

# The preview is downscaled to this width before any overlay is drawn, so the text is
# rendered at the size it is actually displayed at rather than being resampled with
# the frame. That was the whole cause of the unreadable overlay.
DISPLAY_WIDTH = 1120

HELP = [
    "HOLD w = record WEARING     HOLD n = record NOT WEARING     [ ] = change scenario",
    "1 / 2 = one-ear shot (left/right)     + - = crop size     d = crop view     q = quit & save",
]

# The single most important instruction in the whole tool. Recording the two classes
# as separate blocks of time lets background, posture and framing correlate with the
# label; the model then learns those instead of the earbud and collapses the moment
# the scene changes. Measured on the first dataset: crops with the ear blanked out
# scored as well as the full crops.
PROTOCOL = "ALTERNATE w and n every few seconds -- do NOT move between them"


# Key handling is resolved here rather than inline so it can be tested without a
# window. It must never depend on guided mode: an earlier version made the guided
# branch the head of the same if/elif chain as the key handlers, which left every
# key -- including quit and scenario switching -- unreachable whenever guided mode
# was on.
KEY_ACTIONS = {
    "q": "quit",
    "d": "toggle_crops",
    "]": "next_scenario",
    "[": "prev_scenario",
    "+": "crop_up",
    "=": "crop_up",
    "-": "crop_down",
}

# Only meaningful when the operator is doing the labelling by hand.
MANUAL_KEY_ACTIONS = {
    "w": "record_wearing",
    "n": "record_not_wearing",
    "1": "shot_left",
    "2": "shot_right",
}


def resolve_key(key: int, *, guided: bool) -> str | None:
    """Map a cv2 key code to an action name, or None."""
    if key in (255, -1):
        return None
    try:
        char = chr(key)
    except ValueError:
        return None
    if char in KEY_ACTIONS:
        return KEY_ACTIONS[char]
    if not guided:
        return MANUAL_KEY_ACTIONS.get(char)
    return None


# --- guided mode -----------------------------------------------------------
#
# Holding a key by hand reliably produced 13-27 second blocks: roughly one WEARING
# clip and one NOT_WEARING clip per scenario. With a single alternation, everything
# that drifts over those tens of seconds -- posture, hands, light -- is perfectly
# confounded with the label, and the model learns the moment rather than the earbud.
#
# Guided mode takes the timing away from the operator. It cycles
# prepare -> record -> prepare -> record, labelling automatically and recording
# nothing during the prepare phases, so the frames where hands are at the ears mid
# swap never enter the dataset. Many short alternations per scenario are what let a
# clip-grouped split mean anything.

PREPARE_S = 4.0
RECORD_S = 4.0
DEFAULT_REPS = 6


class GuidedRunner:
    """Drives put-in / take-out cycles and reports what to do right now."""

    def __init__(self, reps: int = DEFAULT_REPS, prepare_s: float = PREPARE_S, record_s: float = RECORD_S):
        self.reps = reps
        self.prepare_s = prepare_s
        self.record_s = record_s
        self.reset()

    def reset(self) -> None:
        self.rep = 0
        self.phase = 0  # 0 prep-in, 1 record wearing, 2 prep-out, 3 record not_wearing
        self.t0 = time.monotonic()
        self.done = False

    @property
    def _duration(self) -> float:
        return self.record_s if self.phase in (1, 3) else self.prepare_s

    def label(self) -> str | None:
        """The label to record this instant, or None while preparing."""
        if self.done:
            return None
        return {1: "wearing", 3: "not_wearing"}.get(self.phase)

    def tick(self) -> None:
        if self.done:
            return
        if time.monotonic() - self.t0 < self._duration:
            return
        self.phase = (self.phase + 1) % 4
        self.t0 = time.monotonic()
        if self.phase == 0:
            self.rep += 1
            if self.rep >= self.reps:
                self.done = True

    def remaining(self) -> float:
        return max(0.0, self._duration - (time.monotonic() - self.t0))

    def instruction(self) -> tuple[str, tuple[int, int, int]]:
        if self.done:
            return ("SCENARIO COMPLETE  --  press ] for the next one", (120, 220, 255))
        return {
            0: ("PUT THE EARBUDS IN", (90, 170, 255)),
            1: ("HOLD STILL  --  recording WEARING", (90, 240, 90)),
            2: ("TAKE THE EARBUDS OUT", (90, 170, 255)),
            3: ("HOLD STILL  --  recording NOT WEARING", (90, 240, 90)),
        }[self.phase]


def latest_session_id(root: Path) -> str | None:
    """Most recent session directory, or None. IDs sort chronologically."""
    existing = sorted(p.name for p in root.glob("*") if (p / "labels.jsonl").exists())
    return existing[-1] if existing else None


class Session:
    """One capture sitting.

    A session is the unit the training split groups by, so it must correspond to one
    set of conditions. Continuing an interrupted sitting therefore has to append to
    the same session rather than open a new one: two directories recorded minutes
    apart share lighting, posture and background, and letting the split treat them as
    independent would put near-identical data on both sides of it.
    """

    def __init__(self, root: Path, cfg, session_id: str | None = None):
        self.id = session_id or (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
        self.dir = root / self.id
        self.frames_dir = self.dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.labels_path = self.dir / "labels.jsonl"
        self.cfg = cfg
        self.counts: dict[tuple[str, str], int] = {}
        self._n = 0
        self.resumed = False

        if session_id is not None and self.labels_path.exists():
            self._restore()
            self.resumed = True
        self._fh = self.labels_path.open("a", encoding="utf-8")

    def _restore(self) -> None:
        """Rebuild counts and the frame counter from what is already on disk.

        Without this the counter restarts at 1 and overwrites the existing frames,
        silently destroying the part of the sitting being resumed.
        """
        for line in self.labels_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for label in (row.get("label_left"), row.get("label_right")):
                if label:
                    key = (row.get("scenario_tag", "unknown"), label)
                    self.counts[key] = self.counts.get(key, 0) + 1
        numbered = [int(p.stem) for p in self.frames_dir.glob("*.png") if p.stem.isdigit()]
        self._n = max(numbered, default=0)

    def scenario_counts(self) -> dict[str, int]:
        """Frames recorded per scenario tag, for the resume summary."""
        totals: dict[str, int] = {}
        for (tag, _), n in self.counts.items():
            totals[tag] = totals.get(tag, 0) + n
        return totals

    def add(self, frame, face, label_left, label_right, scenario, crop_half_scale):
        self._n += 1
        name = f"{self._n:06d}.png"
        cv2.imwrite(str(self.frames_dir / name), frame)
        row = {
            "frame_file": name,
            "t": time.time(),
            "label_left": label_left,
            "label_right": label_right,
            "scenario_tag": scenario,
            "yaw": face.pose.yaw_deg,
            "pitch": face.pose.pitch_deg,
            "roll": face.pose.roll_deg,
            "frame_size": list(face.frame_size),
            "crop_half_scale": crop_half_scale,
            # Storing landmarks lets train/ regenerate crops without re-running
            # mediapipe over every saved frame.
            "landmarks": np.round(face.points, 2).tolist(),
        }
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()
        for label in (label_left, label_right):
            if label is not None:
                self.counts[(scenario, label)] = self.counts.get((scenario, label), 0) + 1

    def total(self, label: str) -> int:
        return sum(v for (_, lab), v in self.counts.items() if lab == label)

    def close(self, cfg):
        self._fh.close()
        (self.dir / "session.json").write_text(
            json.dumps(
                {
                    "session_id": self.id,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "counts": {f"{s}|{lab}": n for (s, lab), n in self.counts.items()},
                    "wearing": self.total("wearing"),
                    "not_wearing": self.total("not_wearing"),
                    "detection_config": asdict(cfg.detection),
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def _shade(canvas, y0: int, y1: int, alpha: float = 0.75) -> None:
    """Darken a horizontal band so text has guaranteed contrast over any scene."""
    y0, y1 = max(0, y0), min(canvas.shape[0], y1)
    if y1 <= y0:
        return
    band = canvas[y0:y1]
    canvas[y0:y1] = cv2.addWeighted(band, 1.0 - alpha, np.zeros_like(band), alpha, 0)


def _text(canvas, s, org, *, scale=0.62, colour=(255, 255, 255), thickness=2) -> None:
    """Anti-aliased text with a dark outline. LINE_AA is what keeps edges crisp."""
    cv2.putText(canvas, s, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(canvas, s, org, FONT, scale, colour, thickness, cv2.LINE_AA)


def render(
    frame,
    face,
    boxes,
    scenario,
    session,
    half_scale,
    recording,
    crop_px,
    show_crops,
    blocked=None,
    runner=None,
):
    """Build the preview image.

    The frame is downscaled to DISPLAY_WIDTH *before* anything is drawn on it. Drawing
    on the raw 1920x1080 frame and letting the window shrink it afterwards is what made
    the overlay unreadable -- the text got resampled along with the picture.
    """
    scale = DISPLAY_WIDTH / frame.shape[1]
    canvas = cv2.resize(
        frame, (DISPLAY_WIDTH, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA
    )
    height = canvas.shape[0]

    for box in boxes:
        colour = (80, 230, 80) if box.is_valid else (110, 110, 110)
        cv2.polylines(canvas, [(box_corners(box) * scale).astype(np.int32)], True, colour, 2)
        label = box.side.value if box.is_valid else f"{box.side.value} ({box.status.value})"
        _text(
            canvas,
            label,
            (int((box.cx - box.half) * scale), int((box.cy - box.half) * scale) - 10),
            scale=0.55,
            colour=colour,
        )

    # --- header: what to do right now ---
    tag, prompt = scenario
    _shade(canvas, 0, 108)
    _text(canvas, prompt, (16, 34), scale=0.78, colour=(120, 220, 255), thickness=2)
    _text(canvas, f"scenario: {tag}", (16, 66), scale=0.6, colour=(210, 210, 210))
    (pw, _), _ = cv2.getTextSize(PROTOCOL, FONT, 0.58, 2)
    _text(canvas, PROTOCOL, (DISPLAY_WIDTH - pw - 16, 34), scale=0.58, colour=(90, 210, 255))
    _text(
        canvas,
        f"wearing {session.total('wearing')}   not_wearing {session.total('not_wearing')}"
        f"   |   yaw {face.pose.yaw_deg:+.0f}  pitch {face.pose.pitch_deg:+.0f}"
        f"  roll {face.pose.roll_deg:+.0f}   |   crop {half_scale:.2f}",
        (16, 94),
        scale=0.56,
        colour=(190, 190, 190),
    )

    # --- guided instruction: the largest thing on screen ---
    if runner is not None:
        msg, colour = runner.instruction()
        (tw, _), _ = cv2.getTextSize(msg, FONT, 1.05, 3)
        _shade(canvas, height - 190, height - 78, alpha=0.7)
        _text(canvas, msg, ((DISPLAY_WIDTH - tw) // 2, height - 140), scale=1.05, colour=colour, thickness=3)
        if not runner.done:
            bar = f"{runner.remaining():.1f}s    rep {runner.rep + 1}/{runner.reps}"
            (bw, _), _ = cv2.getTextSize(bar, FONT, 0.7, 2)
            _text(canvas, bar, ((DISPLAY_WIDTH - bw) // 2, height - 100), scale=0.7, colour=(220, 220, 220))
            # Progress bar for the current phase, so the swap is never rushed.
            frac = 1.0 - runner.remaining() / max(runner._duration, 1e-6)
            x0, x1, y0 = 180, DISPLAY_WIDTH - 180, height - 88
            cv2.rectangle(canvas, (x0, y0), (x1, y0 + 8), (70, 70, 70), -1)
            cv2.rectangle(canvas, (x0, y0), (int(x0 + (x1 - x0) * frac), y0 + 8), colour, -1)
        return canvas

    # --- recording banner: impossible to miss ---
    if blocked:
        _shade(canvas, height - 132, height - 78, alpha=0.65)
        msg = f"'{blocked}' is a NOT-WEARING scenario -- press n, or [ ] to switch"
        (tw, _), _ = cv2.getTextSize(msg, FONT, 0.68, 2)
        _text(
            canvas,
            msg,
            ((DISPLAY_WIDTH - tw) // 2, height - 96),
            scale=0.68,
            colour=(80, 200, 255),
            thickness=2,
        )
    elif recording:
        colour = (90, 240, 90) if recording == "wearing" else (90, 170, 255)
        text = f"RECORDING  {recording.replace('_', ' ').upper()}"
        (tw, _), _ = cv2.getTextSize(text, FONT, 1.0, 3)
        _shade(canvas, height - 132, height - 78, alpha=0.6)
        _text(
            canvas,
            text,
            ((DISPLAY_WIDTH - tw) // 2, height - 94),
            scale=1.0,
            colour=colour,
            thickness=3,
        )

    # --- footer: keys, always visible ---
    _shade(canvas, height - 70, height)
    _text(canvas, HELP[0], (16, height - 42), scale=0.58, colour=(235, 235, 235))
    _text(canvas, HELP[1], (16, height - 16), scale=0.58, colour=(180, 180, 180))

    # --- what the classifier actually sees ---
    if show_crops:
        strip = [
            cv2.cvtColor(canonical_crop(frame, b, crop_px), cv2.COLOR_GRAY2BGR) for b in boxes if b.is_valid
        ]
        if strip:
            tile = 132
            preview = np.hstack([cv2.resize(c, (tile, tile), interpolation=cv2.INTER_NEAREST) for c in strip])
            h, w = preview.shape[:2]
            x0, y0 = DISPLAY_WIDTH - w - 14, 120
            canvas[y0 : y0 + h, x0 : x0 + w] = preview
            cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x0 + w + 1, y0 + h + 1), (80, 230, 80), 2)
            _text(canvas, "classifier view", (x0, y0 - 10), scale=0.5, colour=(80, 230, 80))

    return canvas


def main(
    argv=None,
    *,
    resume: bool = False,
    session_id: str | None = None,
    guided: bool = False,
    reps: int = DEFAULT_REPS,
) -> int:
    cfg = config_mod.load()
    paths.ensure_dirs()

    if resume and session_id is None:
        session_id = latest_session_id(paths.sessions_dir())
        if session_id is None:
            print("nothing to resume; starting a new session")

    session = Session(paths.sessions_dir(), cfg, session_id)
    if session.resumed:
        done = session.scenario_counts()
        print(f"RESUMING session {session.id}")
        print(f"  already recorded: {sum(done.values())} crops across {len(done)} scenario(s)")
        for tag, n in sorted(done.items()):
            print(f"    {tag:18} {n}")
        remaining = [t for t, _ in SCENARIOS if t not in done]
        if remaining:
            print(f"  still to cover: {', '.join(remaining)}")
    else:
        print(f"session: {session.dir}")
    print("\n".join(HELP))

    det = cfg.detection
    runner = GuidedRunner(reps) if guided else None
    if runner:
        print(
            f"guided mode: {reps} alternations per scenario, "
            f"{PREPARE_S:.0f}s to swap then {RECORD_S:.0f}s recording"
        )
    half_scale = det.crop_half_scale
    scenario_idx = 0
    debug = True
    last_record = 0.0
    window = "earsonar capture"

    with (
        CameraSource(cfg.camera.index, cfg.camera.width, cfg.camera.height, target_fps=15.0) as cam,
        FaceTracker() as tracker,
    ):
        while True:
            frame = cam.read()
            if frame is None:
                continue
            frame = cv2.flip(frame, 1)

            face = tracker.detect(frame)
            boxes = []
            if face is not None:
                boxes = [
                    ear_box(
                        face.points,
                        side,
                        face.pose,
                        frame_size=face.frame_size,
                        half_scale=half_scale,
                        lateral_offset=det.crop_lateral_offset,
                        vertical_offset=det.crop_vertical_offset,
                        occlusion_ratio=det.occlusion_ratio,
                    )
                    for side in (Side.LEFT, Side.RIGHT)
                ]

            key = cv2.waitKey(1) & 0xFF
            recording = None
            blocked = None
            action = resolve_key(key, guided=runner is not None)

            if action == "quit":
                break
            elif action == "toggle_crops":
                debug = not debug
            elif action in ("next_scenario", "prev_scenario"):
                step = 1 if action == "next_scenario" else -1
                scenario_idx = (scenario_idx + step) % len(SCENARIOS)
                if runner:
                    runner.reset()
            elif action == "crop_up":
                half_scale = min(0.60, half_scale + 0.01)
            elif action == "crop_down":
                half_scale = max(0.05, half_scale - 0.01)
            elif action == "record_wearing":
                if SCENARIOS[scenario_idx][0].startswith(NEGATIVE_ONLY_PREFIX):
                    # Almost always a forgotten scenario switch, not an intent to
                    # label buds-in-hand as worn.
                    blocked = SCENARIOS[scenario_idx][0]
                else:
                    recording = "wearing"
            elif action == "record_not_wearing":
                recording = "not_wearing"
            elif action in ("shot_left", "shot_right") and face is not None:
                side = Side.LEFT if action == "shot_left" else Side.RIGHT
                session.add(
                    frame,
                    face,
                    "wearing" if side is Side.LEFT else None,
                    "wearing" if side is Side.RIGHT else None,
                    SCENARIOS[scenario_idx][0],
                    half_scale,
                )
                print(f"  single-ear sample: {side.value}")

            # Guided mode owns the labelling; it runs alongside key handling, never
            # in place of it.
            if runner is not None:
                runner.tick()
                recording = runner.label()
                if recording == "wearing" and SCENARIOS[scenario_idx][0].startswith(NEGATIVE_ONLY_PREFIX):
                    recording = None

            if (
                recording
                and face is not None
                and pose_is_usable(
                    face.pose,
                    max_pitch_deg=det.max_pitch_deg,
                    max_yaw_near_deg=det.max_yaw_near_deg,
                )
                and time.monotonic() - last_record >= 1.0 / RECORD_FPS
            ):
                last_record = time.monotonic()
                # Only label ears the geometry considers usable this frame.
                lab = {Side.LEFT: None, Side.RIGHT: None}
                for box in boxes:
                    if box.is_valid:
                        lab[box.side] = recording
                if any(lab.values()):
                    session.add(
                        frame,
                        face,
                        lab[Side.LEFT],
                        lab[Side.RIGHT],
                        SCENARIOS[scenario_idx][0],
                        half_scale,
                    )

            if face is not None:
                canvas = render(
                    frame,
                    face,
                    boxes,
                    SCENARIOS[scenario_idx],
                    session,
                    half_scale,
                    recording,
                    det.crop_px,
                    debug,
                    blocked,
                    runner,
                )
            else:
                scale = DISPLAY_WIDTH / frame.shape[1]
                canvas = cv2.resize(
                    frame,
                    (DISPLAY_WIDTH, int(round(frame.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                # Distinguish "camera is dead" from "you are out of shot". A stuck
                # webcam still opens and still returns ok=True, so a bare "no face
                # detected" sends you looking in entirely the wrong place.
                _shade(canvas, 0, 96)
                if float(frame.std()) < 1.0:
                    _text(
                        canvas,
                        "CAMERA IS NOT CAPTURING -- frames are blank",
                        (16, 40),
                        scale=0.8,
                        colour=(90, 90, 255),
                        thickness=2,
                    )
                    _text(
                        canvas,
                        "Unplug and replug the webcam, and check the lens is not covered.",
                        (16, 74),
                        scale=0.6,
                        colour=(200, 200, 200),
                    )
                else:
                    _text(
                        canvas,
                        "no face detected -- nothing is being recorded",
                        (16, 40),
                        scale=0.8,
                        colour=(90, 90, 255),
                        thickness=2,
                    )
                    _text(
                        canvas,
                        "Move into frame so both ears are visible.",
                        (16, 74),
                        scale=0.6,
                        colour=(200, 200, 200),
                    )

            cv2.imshow(window, canvas)

        cv2.destroyAllWindows()

    session.close(cfg)
    print(f"\nsaved {session.total('wearing')} wearing / {session.total('not_wearing')} not_wearing")
    print(f"session dir: {session.dir}")
    if half_scale != det.crop_half_scale:
        print(f"\nNOTE: you tuned crop_half_scale to {half_scale:.2f}.")
        print("Put that in config.toml under [detection] before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
