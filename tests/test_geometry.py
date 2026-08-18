from __future__ import annotations

import math

import numpy as np
import pytest

from earsonar.vision.geometry import (
    CHIN_IDX,
    FOREHEAD_IDX,
    LEFT_TRAGION_IDX,
    NOSE_BRIDGE_IDX,
    RIGHT_TRAGION_IDX,
    EarStatus,
    HeadPose,
    Side,
    box_corners,
    canonical_crop,
    ear_box,
    face_scale,
    head_pose_from_matrix,
    pose_is_usable,
    tragion_anchor,
)

FRAME = (1280, 720)


def synth_face(cx=640.0, cy=360.0, height=200.0, roll_deg=0.0, turn=0.0) -> np.ndarray:
    """A minimal synthetic landmark array.

    `turn` in (-1, 1) simulates yaw by compressing one side's lateral extent toward
    the midline, which is what a real turning head does and what the occlusion test
    keys off. Positive turn hides the RIGHT ear.
    """
    pts = np.zeros((478, 2), dtype=np.float64)
    theta = math.radians(roll_deg)
    c, s = math.cos(theta), math.sin(theta)

    def place(idx, dx, dy):
        # dx right, dy up in face-local space -> image space (y down), with roll.
        x = c * dx - s * (-dy)
        y = s * dx + c * (-dy)
        pts[idx] = (cx + x, cy + y)

    place(FOREHEAD_IDX, 0.0, height / 2)
    place(CHIN_IDX, 0.0, -height / 2)
    place(NOSE_BRIDGE_IDX, 0.0, height * 0.1)
    right_extent = height * 0.4 * (1.0 - max(0.0, turn))
    left_extent = height * 0.4 * (1.0 - max(0.0, -turn))
    for i in RIGHT_TRAGION_IDX:
        place(i, -right_extent, 0.0)
    for i in LEFT_TRAGION_IDX:
        place(i, left_extent, 0.0)
    return pts


FRONTAL = HeadPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)


# --- pose ------------------------------------------------------------------


def test_identity_matrix_is_zero_pose():
    pose = head_pose_from_matrix(np.eye(4))
    assert pose.yaw_deg == pytest.approx(0.0, abs=1e-6)
    assert pose.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert pose.roll_deg == pytest.approx(0.0, abs=1e-6)


def test_yaw_is_recovered_from_matrix():
    a = math.radians(30.0)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    assert head_pose_from_matrix(m).yaw_deg == pytest.approx(30.0, abs=1e-4)


def test_bad_matrix_shape_rejected():
    with pytest.raises(ValueError, match="4x4"):
        head_pose_from_matrix(np.eye(3))


def test_pose_gate():
    assert pose_is_usable(FRONTAL)
    assert not pose_is_usable(HeadPose(0.0, 45.0, 0.0))  # looking down at keyboard
    assert not pose_is_usable(HeadPose(70.0, 0.0, 0.0))  # turned too far


# --- scale invariance ------------------------------------------------------


def test_face_scale_is_face_height():
    assert face_scale(synth_face(height=200.0)) == pytest.approx(200.0)


def test_box_size_scales_with_face():
    """Sitting closer must grow the crop, not change what it contains."""
    small = ear_box(synth_face(height=100.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    large = ear_box(synth_face(height=200.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    assert large.half == pytest.approx(2.0 * small.half)


def test_box_tracks_face_translation():
    a = ear_box(synth_face(cx=400.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    b = ear_box(synth_face(cx=500.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    assert b.cx - a.cx == pytest.approx(100.0)
    assert b.cy == pytest.approx(a.cy)


# --- placement -------------------------------------------------------------


def test_anchors_are_on_the_correct_sides():
    pts = synth_face()
    assert tragion_anchor(pts, Side.RIGHT)[0] < 640.0 < tragion_anchor(pts, Side.LEFT)[0]


def test_box_sits_outboard_of_the_tragion():
    """The lateral offset must push the crop away from the face, not into it."""
    pts = synth_face()
    for side in (Side.LEFT, Side.RIGHT):
        anchor = tragion_anchor(pts, side)
        box = ear_box(pts, side, FRONTAL, frame_size=FRAME)
        outward = abs(box.cx - 640.0) - abs(anchor[0] - 640.0)
        assert outward > 0, f"{side} box drifted inward"


# --- roll ------------------------------------------------------------------


def test_upright_face_needs_no_rotation():
    box = ear_box(synth_face(roll_deg=0.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    assert box.angle_deg == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("roll", [-25.0, -10.0, 10.0, 25.0])
def test_rolled_face_produces_matching_correction(roll):
    box = ear_box(synth_face(roll_deg=roll), Side.RIGHT, FRONTAL, frame_size=FRAME)
    assert box.angle_deg == pytest.approx(roll, abs=1e-4)


def test_corners_form_a_square_of_the_right_size():
    box = ear_box(synth_face(roll_deg=15.0), Side.LEFT, FRONTAL, frame_size=FRAME)
    corners = box_corners(box)
    sides = [np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]
    assert all(s == pytest.approx(2 * box.half, rel=1e-6) for s in sides)


# --- gating ----------------------------------------------------------------


def test_frontal_pose_leaves_both_ears_valid():
    pts = synth_face()
    for side in (Side.LEFT, Side.RIGHT):
        assert ear_box(pts, side, FRONTAL, frame_size=FRAME).is_valid


def test_turning_occludes_the_far_ear():
    """The far ear's lateral extent collapses toward the midline when the head turns."""
    pts = synth_face(turn=0.6)  # hides the right ear
    assert ear_box(pts, Side.RIGHT, FRONTAL, frame_size=FRAME).status is EarStatus.OCCLUDED
    assert ear_box(pts, Side.LEFT, FRONTAL, frame_size=FRAME).is_valid


def test_turning_the_other_way_occludes_the_other_ear():
    pts = synth_face(turn=-0.6)
    assert ear_box(pts, Side.LEFT, FRONTAL, frame_size=FRAME).status is EarStatus.OCCLUDED
    assert ear_box(pts, Side.RIGHT, FRONTAL, frame_size=FRAME).is_valid


def test_slight_turn_keeps_both_ears():
    pts = synth_face(turn=0.2)
    assert ear_box(pts, Side.RIGHT, FRONTAL, frame_size=FRAME).is_valid
    assert ear_box(pts, Side.LEFT, FRONTAL, frame_size=FRAME).is_valid


def test_occlusion_is_independent_of_the_pose_matrix_sign():
    """Regression: an earlier yaw-sign implementation inverted under a mirrored frame.

    Occlusion must follow the landmark geometry, so passing a contradictory pose
    must not change the verdict.
    """
    pts = synth_face(turn=0.6)
    for yaw in (-60.0, 0.0, 60.0):
        pose = HeadPose(yaw_deg=yaw, pitch_deg=0.0, roll_deg=0.0)
        assert ear_box(pts, Side.RIGHT, pose, frame_size=FRAME).status is EarStatus.OCCLUDED
        assert ear_box(pts, Side.LEFT, pose, frame_size=FRAME).is_valid


def test_mirroring_the_frame_mirrors_the_verdict_consistently():
    """Flipping the image must swap which ear is occluded, never invert the logic."""
    pts = synth_face(turn=0.6)
    mirrored = pts.copy()
    mirrored[:, 0] = FRAME[0] - mirrored[:, 0]
    # After mirroring, the anatomically-right landmark group sits on the other side,
    # so the *visible* ear is still exactly one of the two and still valid.
    statuses = {
        side: ear_box(mirrored, side, FRONTAL, frame_size=FRAME).status for side in (Side.LEFT, Side.RIGHT)
    }
    assert sorted(s.value for s in statuses.values()) == ["occluded", "valid"]


def test_box_off_the_edge_is_rejected():
    pts = synth_face(cx=30.0)  # face jammed against the left edge
    assert ear_box(pts, Side.RIGHT, FRONTAL, frame_size=FRAME).status is EarStatus.OUT_OF_FRAME


# --- crop extraction -------------------------------------------------------


def test_crop_shape_and_dtype():
    image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    box = ear_box(synth_face(), Side.RIGHT, FRONTAL, frame_size=FRAME)
    crop = canonical_crop(image, box, out_px=64)
    assert crop.shape == (64, 64)
    assert crop.dtype == np.uint8


def test_left_crops_are_mirrored_to_canonical_right():
    """A symmetric scene must yield identical crops for both ears after mirroring."""
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    # A marker outboard of each ear, mirrored about the face centre line.
    image[340:380, 380:420] = 255
    image[340:380, 860:900] = 255
    pts = synth_face()
    right = canonical_crop(image, ear_box(pts, Side.RIGHT, FRONTAL, frame_size=FRAME), out_px=64)
    left = canonical_crop(image, ear_box(pts, Side.LEFT, FRONTAL, frame_size=FRAME), out_px=64)
    assert np.array_equal(right, left)


def test_crop_is_scale_invariant():
    """The same scene at two distances must produce near-identical patches.

    The stimulus is deliberately low-frequency. Pure noise would fail this for
    reasons that have nothing to do with the geometry -- resampling noise to two
    different sizes aliases differently -- and real ear imagery at 64px is smooth.
    """
    import cv2

    yy, xx = np.mgrid[0:200, 0:200].astype(np.float64)
    base = (
        (120 + 60 * np.sin(2 * np.pi * xx / 200.0) + 50 * np.cos(2 * np.pi * yy / 160.0))
        .clip(0, 255)
        .astype(np.uint8)
    )

    small_img = np.zeros((720, 1280), dtype=np.uint8)
    large_img = np.zeros((720, 1280), dtype=np.uint8)
    small_box = ear_box(synth_face(height=100.0), Side.RIGHT, FRONTAL, frame_size=FRAME)
    large_box = ear_box(synth_face(height=200.0), Side.RIGHT, FRONTAL, frame_size=FRAME)

    for img, box in ((small_img, small_box), (large_img, large_box)):
        size = int(2 * box.half)
        patch = cv2.resize(base, (size, size), interpolation=cv2.INTER_AREA)
        x0, y0 = int(box.cx - box.half), int(box.cy - box.half)
        img[y0 : y0 + size, x0 : x0 + size] = patch

    a = canonical_crop(small_img, small_box, out_px=64).astype(float)
    b = canonical_crop(large_img, large_box, out_px=64).astype(float)
    assert np.abs(a - b).mean() < 12.0
