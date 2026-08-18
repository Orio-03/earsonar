"""Configuration: TOML -> validated dataclasses.

No device IDs anywhere. Targets are resolved by friendlyName against Sonar's live
device list, because IDs are opaque and a disconnected Bluetooth device has no entry
at all.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .sonar.constants import RENDER_CHANNELS


@dataclass
class TargetsConfig:
    iem_name: str = "USB-C to 3.5mm Headphone Jack Adapter"
    speaker_name: str = "JBL Charge 5"


@dataclass
class SonarConfig:
    channels: tuple[str, ...] = RENDER_CHANNELS
    timeout_s: float = 3.0
    poll_interval_s: float = 30.0


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: float = 8.0


@dataclass
class DetectionConfig:
    # Probability bands. Between p_low and p_high a frame casts no vote.
    p_high: float = 0.85
    p_low: float = 0.15
    # Widened band when only one ear is visible.
    p_high_single: float = 0.90
    p_low_single: float = 0.10
    # Disagreement above this between the two ears means abstain.
    max_ear_disagreement: float = 0.50
    # Head-pose gating, degrees.
    max_yaw_both_deg: float = 25.0
    max_yaw_near_deg: float = 55.0
    max_pitch_deg: float = 30.0
    # Ear crop geometry, in units of face height S = ||p10 - p152||.
    #
    # 0.20/0.18 frames the whole pinna with margin, but that margin is background,
    # and background is what the model latches onto when the capture protocol lets it
    # correlate with the label. Measured over three sessions, tightening to 0.16/0.16
    # halved the background leak (68% -> 44%) and lifted hard-negative accuracy
    # (0.576 -> 0.646). Tighter still (0.13, 0.11) gained nothing and got noisier.
    #
    # This is a mitigation, not a cure: a 44% leak is still large, and the real fix is
    # interleaving the two classes during capture so nothing but the ear correlates
    # with the label.
    crop_half_scale: float = 0.16
    crop_lateral_offset: float = 0.16
    crop_vertical_offset: float = 0.02
    crop_px: int = 64
    # Far ear counts as occluded when its lateral extent falls below this fraction
    # of the near ear's. Measured on live frames, a near-frontal pose still gives a
    # ratio around 0.66 here, so anything near 0.70 would mark one ear occluded
    # almost always. Single-ear operation is expected and handled by the widened
    # p_high_single / p_low_single band.
    occlusion_ratio: float = 0.55


@dataclass
class DecisionConfig:
    confirm_to_iem_s: float = 2.5
    # Asymmetric on purpose: switching to the speaker is the loud, socially costly
    # error, so it needs more evidence than switching to the (silent) IEM.
    confirm_to_speaker_s: float = 5.0
    min_confirm_ratio: float = 0.80
    min_decisive_frames: int = 15
    unknown_after_s: float = 2.0
    switch_cooldown_s: float = 20.0
    manual_override_minutes: float = 30.0


@dataclass
class CallGuardConfig:
    enabled: bool = True
    blocks: tuple[str, ...] = ("to_speaker",)
    processes: tuple[str, ...] = ("Discord.exe", "ms-teams.exe", "Zoom.exe", "slack.exe")
    active_for_s: float = 10.0


@dataclass
class Config:
    dry_run: bool = False
    targets: TargetsConfig = field(default_factory=TargetsConfig)
    sonar: SonarConfig = field(default_factory=SonarConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    call_guard: CallGuardConfig = field(default_factory=CallGuardConfig)

    def validate(self) -> None:
        _validate(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SECTIONS = {
    "targets": TargetsConfig,
    "sonar": SonarConfig,
    "camera": CameraConfig,
    "detection": DetectionConfig,
    "decision": DecisionConfig,
    "call_guard": CallGuardConfig,
}


def _build_section(name: str, cls: type, raw: Any) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{name}] must be a table, got {type(raw).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ConfigError(
            f"[{name}] has unknown key(s): {', '.join(sorted(unknown))}. "
            f"Valid keys: {', '.join(sorted(known))}"
        )
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        # TOML has no tuple type; normalise arrays for tuple-typed fields.
        if isinstance(getattr(cls(), key), tuple) and isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def load(path: Path | None = None) -> Config:
    """Load config from `path`, falling back to defaults when the file is absent."""
    from . import paths

    path = path or paths.config_file()
    if not path.exists():
        cfg = Config()
        cfg.validate()
        return cfg

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from e
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e}") from e

    unknown_top = set(raw) - set(_SECTIONS) - {"dry_run"}
    if unknown_top:
        raise ConfigError(f"unknown top-level key(s): {', '.join(sorted(unknown_top))}")

    kwargs: dict[str, Any] = {}
    if "dry_run" in raw:
        if not isinstance(raw["dry_run"], bool):
            raise ConfigError("dry_run must be a boolean")
        kwargs["dry_run"] = raw["dry_run"]
    for name, cls in _SECTIONS.items():
        if name in raw:
            kwargs[name] = _build_section(name, cls, raw[name])

    cfg = Config(**kwargs)
    cfg.validate()
    return cfg


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _validate(cfg: Config) -> None:
    for section in (
        cfg.targets,
        cfg.sonar,
        cfg.camera,
        cfg.detection,
        cfg.decision,
        cfg.call_guard,
    ):
        _require(is_dataclass(section), "internal: section is not a dataclass")

    t = cfg.targets
    _require(bool(t.iem_name.strip()), "targets.iem_name must not be empty")
    _require(bool(t.speaker_name.strip()), "targets.speaker_name must not be empty")
    _require(
        t.iem_name.strip().lower() != t.speaker_name.strip().lower(),
        "targets.iem_name and targets.speaker_name must differ",
    )

    s = cfg.sonar
    _require(len(s.channels) > 0, "sonar.channels must not be empty")
    bad = set(s.channels) - set(RENDER_CHANNELS)
    _require(
        not bad,
        f"sonar.channels contains non-render channel(s): {', '.join(sorted(bad))}. "
        f"Only {', '.join(RENDER_CHANNELS)} may be written -- 'mic' is a capture channel.",
    )
    _require(s.timeout_s > 0, "sonar.timeout_s must be > 0")
    _require(s.poll_interval_s > 0, "sonar.poll_interval_s must be > 0")

    c = cfg.camera
    _require(c.index >= 0, "camera.index must be >= 0")
    _require(c.width > 0 and c.height > 0, "camera.width and camera.height must be > 0")
    _require(0 < c.target_fps <= 60, "camera.target_fps must be in (0, 60]")

    d = cfg.detection
    for name in ("p_high", "p_low", "p_high_single", "p_low_single", "max_ear_disagreement"):
        _require(0.0 <= getattr(d, name) <= 1.0, f"detection.{name} must be in [0, 1]")
    _require(d.p_low < d.p_high, "detection.p_low must be < detection.p_high")
    _require(
        d.p_low_single < d.p_high_single,
        "detection.p_low_single must be < detection.p_high_single",
    )
    _require(
        0 < d.max_yaw_both_deg < d.max_yaw_near_deg <= 90,
        "detection: require 0 < max_yaw_both_deg < max_yaw_near_deg <= 90",
    )
    _require(0 < d.max_pitch_deg <= 90, "detection.max_pitch_deg must be in (0, 90]")
    _require(d.crop_half_scale > 0, "detection.crop_half_scale must be > 0")
    _require(d.crop_px >= 16, "detection.crop_px must be >= 16")

    k = cfg.decision
    _require(k.confirm_to_iem_s > 0, "decision.confirm_to_iem_s must be > 0")
    _require(k.confirm_to_speaker_s > 0, "decision.confirm_to_speaker_s must be > 0")
    _require(
        0.5 < k.min_confirm_ratio <= 1.0,
        "decision.min_confirm_ratio must be in (0.5, 1.0] -- a majority is the minimum meaningful bar",
    )
    _require(k.min_decisive_frames >= 1, "decision.min_decisive_frames must be >= 1")
    _require(k.unknown_after_s > 0, "decision.unknown_after_s must be > 0")
    _require(k.switch_cooldown_s >= 0, "decision.switch_cooldown_s must be >= 0")
    _require(k.manual_override_minutes >= 0, "decision.manual_override_minutes must be >= 0")

    g = cfg.call_guard
    valid_blocks = {"to_speaker", "to_iem"}
    bad_blocks = set(g.blocks) - valid_blocks
    _require(
        not bad_blocks,
        f"call_guard.blocks contains unknown value(s): {', '.join(sorted(bad_blocks))}. "
        f"Valid: {', '.join(sorted(valid_blocks))}",
    )
    _require(g.active_for_s >= 0, "call_guard.active_for_s must be >= 0")
