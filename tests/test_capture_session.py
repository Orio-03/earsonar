"""Session resume.

Quitting part-way through a sitting must be recoverable. Continuing has to append to
the SAME session directory, because a session is the unit the training split groups
by -- two directories recorded minutes apart share lighting, posture and background,
so treating them as independent puts near-identical data on both sides of the split.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from earsonar.config import Config
from earsonar.tools.capture import Session, latest_session_id
from earsonar.vision.geometry import HeadPose
from earsonar.vision.landmarks import FaceObservation

CFG = Config()
FRAME = np.full((48, 64, 3), 120, dtype=np.uint8)


def face():
    return FaceObservation(points=np.zeros((478, 2)), pose=HeadPose(0.0, 0.0, 0.0), frame_size=(64, 48))


def record(session, n, label="wearing", scenario="neutral"):
    for _ in range(n):
        session.add(FRAME, face(), label, label, scenario, 0.16)


def test_new_session_gets_a_fresh_id(tmp_path):
    a = Session(tmp_path, CFG)
    b = Session(tmp_path, CFG)
    assert a.id != b.id
    assert a.resumed is False


def test_latest_session_id_picks_the_most_recent(tmp_path):
    assert latest_session_id(tmp_path) is None
    first = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(first, 1)
    first.close(CFG)
    second = Session(tmp_path, CFG, "20260102-000000-bbb")
    record(second, 1)
    second.close(CFG)
    assert latest_session_id(tmp_path) == "20260102-000000-bbb"


def test_resume_appends_and_does_not_overwrite_frames(tmp_path):
    """The dangerous failure: restarting the counter silently destroys earlier frames."""
    first = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(first, 5)
    first.close(CFG)
    before = sorted(p.name for p in (tmp_path / "20260101-000000-aaa" / "frames").glob("*.png"))
    assert len(before) == 5

    resumed = Session(tmp_path, CFG, "20260101-000000-aaa")
    assert resumed.resumed is True
    record(resumed, 3)
    resumed.close(CFG)

    after = sorted(p.name for p in (tmp_path / "20260101-000000-aaa" / "frames").glob("*.png"))
    assert len(after) == 8, "resuming overwrote existing frames"
    assert before == after[:5]


def test_resume_restores_counts(tmp_path):
    first = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(first, 4, "wearing")
    record(first, 6, "not_wearing")
    first.close(CFG)

    resumed = Session(tmp_path, CFG, "20260101-000000-aaa")
    # Two ears per frame, so counts are doubled.
    assert resumed.total("wearing") == 8
    assert resumed.total("not_wearing") == 12
    record(resumed, 1, "wearing")
    assert resumed.total("wearing") == 10


def test_resume_reports_scenarios_already_covered(tmp_path):
    first = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(first, 3, scenario="neutral")
    record(first, 2, scenario="head_left_20")
    first.close(CFG)

    resumed = Session(tmp_path, CFG, "20260101-000000-aaa")
    covered = resumed.scenario_counts()
    assert set(covered) == {"neutral", "head_left_20"}
    assert covered["neutral"] == 6


def test_every_label_row_points_at_a_real_frame_after_resume(tmp_path):
    first = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(first, 4)
    first.close(CFG)
    resumed = Session(tmp_path, CFG, "20260101-000000-aaa")
    record(resumed, 4)
    resumed.close(CFG)

    session_dir = tmp_path / "20260101-000000-aaa"
    names = []
    for line in (session_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            names.append(json.loads(line)["frame_file"])
    assert len(names) == 8
    assert len(set(names)) == 8, "duplicate frame_file entries -- frames were overwritten"
    for name in names:
        assert (session_dir / "frames" / name).exists()


def test_resuming_a_missing_session_starts_clean(tmp_path):
    session = Session(tmp_path, CFG, "20260101-000000-nope")
    assert session.resumed is False
    assert session.total("wearing") == 0


@pytest.mark.parametrize("label", ["wearing", "not_wearing"])
def test_totals_survive_two_resumes(tmp_path, label):
    for _ in range(3):
        s = Session(tmp_path, CFG, "20260101-000000-aaa")
        record(s, 2, label)
        s.close(CFG)
    final = Session(tmp_path, CFG, "20260101-000000-aaa")
    assert final.total(label) == 12
