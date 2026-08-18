from __future__ import annotations

import pytest

from earsonar import config
from earsonar.errors import ConfigError


def write(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_defaults_are_valid():
    config.Config().validate()


def test_missing_file_falls_back_to_defaults(tmp_path):
    cfg = config.load(tmp_path / "nope.toml")
    assert cfg.targets.speaker_name == "JBL Charge 5"
    assert cfg.dry_run is False


def test_roundtrip(tmp_path):
    cfg = config.load(
        write(
            tmp_path,
            """
dry_run = true
[targets]
iem_name = "USB-C to 3.5mm"
speaker_name = "JBL"
[decision]
confirm_to_speaker_s = 8.0
""",
        )
    )
    assert cfg.dry_run is True
    assert cfg.targets.iem_name == "USB-C to 3.5mm"
    assert cfg.decision.confirm_to_speaker_s == 8.0
    assert cfg.decision.confirm_to_iem_s == 2.5  # untouched default


def test_mic_is_rejected_in_channels(tmp_path):
    """Routing 'mic' would move the microphone -- config must refuse it outright."""
    with pytest.raises(ConfigError, match="capture channel"):
        config.load(write(tmp_path, '[sonar]\nchannels = ["game", "mic"]\n'))


def test_channels_accepts_a_render_subset(tmp_path):
    cfg = config.load(write(tmp_path, '[sonar]\nchannels = ["game", "media"]\n'))
    assert cfg.sonar.channels == ("game", "media")


def test_unknown_key_is_named(tmp_path):
    with pytest.raises(ConfigError, match="speakr_name"):
        config.load(write(tmp_path, '[targets]\nspeakr_name = "JBL"\n'))


def test_unknown_section_is_named(tmp_path):
    with pytest.raises(ConfigError, match="detecton"):
        config.load(write(tmp_path, "[detecton]\np_high = 0.9\n"))


def test_malformed_toml(tmp_path):
    with pytest.raises(ConfigError, match="not valid TOML"):
        config.load(write(tmp_path, "[targets\n"))


def test_identical_targets_rejected(tmp_path):
    with pytest.raises(ConfigError, match="must differ"):
        config.load(write(tmp_path, '[targets]\niem_name = "X"\nspeaker_name = "x"\n'))


@pytest.mark.parametrize(
    "body,match",
    [
        ("[detection]\np_low = 0.9\np_high = 0.2\n", "p_low must be <"),
        ("[detection]\np_high = 1.5\n", r"must be in \[0, 1\]"),
        ("[detection]\nmax_yaw_both_deg = 70.0\n", "max_yaw_both_deg < max_yaw_near_deg"),
        ("[decision]\nmin_confirm_ratio = 0.4\n", "min_confirm_ratio"),
        ("[decision]\nconfirm_to_iem_s = 0\n", "confirm_to_iem_s"),
        ("[camera]\ntarget_fps = 0\n", "target_fps"),
        ("[sonar]\ntimeout_s = -1\n", "timeout_s"),
        ('[call_guard]\nblocks = ["to_moon"]\n', "to_moon"),
        ('[targets]\niem_name = "  "\n', "must not be empty"),
    ],
)
def test_validation_rejects(tmp_path, body, match):
    with pytest.raises(ConfigError, match=match):
        config.load(write(tmp_path, body))
