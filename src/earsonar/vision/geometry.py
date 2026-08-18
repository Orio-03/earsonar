"""Ear-region geometry.

Pure numpy: no camera, no mediapipe, no I/O -- so all of it is unit-testable.

The face mesh does not cover the pinna, so ear crops are *constructed* from mesh
landmarks rather than read off them. Crops are roll-corrected and scale-normalised
before classification, which removes two whole axes of nuisance variation and
roughly halves the training data needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

# --- landmark indices (MediaPipe FaceMesh / FaceLandmarker, 478-point topology) ---
#
# The tragion (front of the ear canal) sits at the widest point of the face oval.
# Averaging a group rather than trusting one landmark keeps the anchor steady when
# an individual point jitters.
#
# Only the two widest face-oval points plus the temple point above each are used.
# The jawline members of the obvious group (93, 132, 137 and mirrors) sit well
# forward and below the ear canal, and averaging them drags the anchor onto the
# cheek -- verified against live frames.
RIGHT_TRAGION_IDX = (234, 227)
LEFT_TRAGION_IDX = (454, 447)
FOREHEAD_IDX = 10
CHIN_IDX = 152
NOSE_BRIDGE_IDX = 168


class Side(StrEnum):
    LEFT = "left"
    RIGHT = "right"


class EarStatus(StrEnum):
    VALID = "valid"
    OCCLUDED = "occluded"  # head turned too far for this ear
    OUT_OF_FRAME = "out_of_frame"


@dataclass(frozen=True)
class HeadPose:
    yaw_deg: float  # >0 = subject turning to their own left
    pitch_deg: float  # >0 = looking up
    roll_deg: float  # head tilt in the image plane


@dataclass(frozen=True)
class EarBox:
    """An upright, scale-normalised square around one ear, in image pixels."""

    side: Side
    cx: float
    cy: float
    half: float
    angle_deg: float  # rotation to apply so the ear comes out upright
    status: EarStatus = EarStatus.VALID

    @property
    def is_valid(self) -> bool:
        return self.status is EarStatus.VALID


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    """(N, 2) float array of image-space landmark positions."""
    return np.array([[lm.x * width, lm.y * height] for lm in landmarks], dtype=np.float64)


def head_pose_from_matrix(matrix) -> HeadPose:
    """Euler angles from the 4x4 facial transformation matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transformation matrix, got {m.shape}")
    r = m[:3, :3]
    sy = math.hypot(r[2, 1], r[2, 2])
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], sy))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)


def face_scale(points: np.ndarray) -> float:
    """Face height in pixels: forehead to chin.

    Chosen over bitragion width because face height is nearly invariant under yaw,
    and yaw is the dominant nuisance variable here -- a width-based scale would
    shrink as the head turns and drag the crop size with it.
    """
    return float(np.linalg.norm(points[FOREHEAD_IDX] - points[CHIN_IDX]))


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0])


def tragion_anchor(points: np.ndarray, side: Side) -> np.ndarray:
    idx = LEFT_TRAGION_IDX if side is Side.LEFT else RIGHT_TRAGION_IDX
    return points[list(idx)].mean(axis=0)


def face_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (midpoint, up_unit, lateral_unit) in image space.

    Derived from the face's own 2D geometry rather than by projecting the 3D pose
    matrix, so it stays correct under roll and yaw with no handedness ambiguity --
    and, critically, it is unaffected by whether the frame was mirrored.
    """
    up = _unit(points[FOREHEAD_IDX] - points[CHIN_IDX])
    lateral = np.array([-up[1], up[0]])  # up rotated 90 degrees
    midpoint = (points[FOREHEAD_IDX] + points[CHIN_IDX]) / 2.0
    return midpoint, up, lateral


def lateral_extents(points: np.ndarray) -> dict[Side, float]:
    """Signed distance of each tragion anchor from the face midline."""
    midpoint, _, lateral = face_axes(points)
    return {
        side: float(np.dot(tragion_anchor(points, side) - midpoint, lateral))
        for side in (Side.LEFT, Side.RIGHT)
    }


def ear_box(
    points: np.ndarray,
    side: Side,
    pose: HeadPose | None = None,
    *,
    frame_size: tuple[int, int],
    half_scale: float = 0.20,
    lateral_offset: float = 0.18,
    vertical_offset: float = 0.02,
    occlusion_ratio: float = 0.55,
    **_ignored,
) -> EarBox:
    """Construct one ear's crop box, with occlusion and framing gates applied.

    Occlusion is decided geometrically, not from the pose matrix's yaw sign. When
    the head turns, the far ear's anchor collapses toward the face midline, so
    comparing the two lateral extents detects it directly. That is immune both to
    Euler-angle sign conventions and to the frame being mirrored -- an earlier
    yaw-sign implementation marked the visible ear occluded and the hidden one
    valid, because flipping the frame swaps MediaPipe's anatomical left and right.
    """
    scale = face_scale(points)
    anchor = tragion_anchor(points, side)
    _, up, lateral = face_axes(points)

    extents = lateral_extents(points)
    this_extent = extents[side]
    other_extent = extents[Side.RIGHT if side is Side.LEFT else Side.LEFT]

    # Outward direction for this side, pointing away from the midline.
    outward = lateral * (1.0 if this_extent >= 0 else -1.0)

    center = anchor + lateral_offset * scale * outward + vertical_offset * scale * up
    half = half_scale * scale

    # Rotation that brings the head upright. Image y grows downward, so `up`
    # pointing straight up is (0, -1); the angle is measured from that.
    angle_deg = math.degrees(math.atan2(up[0], -up[1]))

    status = EarStatus.VALID
    if abs(this_extent) < occlusion_ratio * abs(other_extent):
        # This ear has swung behind the head.
        status = EarStatus.OCCLUDED
    elif not _box_within_frame(center, half, frame_size):
        status = EarStatus.OUT_OF_FRAME

    return EarBox(
        side=side,
        cx=float(center[0]),
        cy=float(center[1]),
        half=float(half),
        angle_deg=float(angle_deg),
        status=status,
    )


def _box_within_frame(center: np.ndarray, half: float, frame_size: tuple[int, int]) -> bool:
    width, height = frame_size
    return bool(
        center[0] - half >= 0
        and center[1] - half >= 0
        and center[0] + half <= width
        and center[1] + half <= height
    )


def pose_is_usable(pose: HeadPose, *, max_pitch_deg: float = 30.0, max_yaw_near_deg: float = 55.0) -> bool:
    """Whole-frame gate: beyond these angles the mesh degrades and crops mislead."""
    return abs(pose.pitch_deg) <= max_pitch_deg and abs(pose.yaw_deg) <= max_yaw_near_deg


def extract_crop(image: np.ndarray, box: EarBox, out_px: int = 64, *, mirror: bool = False):
    """Cut `box` out of `image` as an upright, square, `out_px` grayscale patch.

    `mirror` flips left-ear crops horizontally so every crop is canonically a right
    ear. That lets a single classifier serve both sides and doubles effective data.
    """
    import cv2

    # One affine that rotates by -angle, scales the box to out_px, and maps the box
    # centre to the patch centre.
    scale = out_px / (2.0 * box.half)
    theta = math.radians(box.angle_deg)
    cos_t, sin_t = math.cos(theta) * scale, math.sin(theta) * scale
    rot = np.array(
        [
            [cos_t, sin_t, out_px / 2.0 - (cos_t * box.cx + sin_t * box.cy)],
            [-sin_t, cos_t, out_px / 2.0 - (-sin_t * box.cx + cos_t * box.cy)],
        ],
        dtype=np.float64,
    )

    patch = cv2.warpAffine(
        image, rot, (out_px, out_px), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
    )
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if mirror:
        patch = cv2.flip(patch, 1)
    return patch


def canonical_crop(image: np.ndarray, box: EarBox, out_px: int = 64):
    """Crop normalised to a right ear, ready for the classifier."""
    return extract_crop(image, box, out_px, mirror=box.side is Side.LEFT)


def box_corners(box: EarBox) -> np.ndarray:
    """(4, 2) corners of the rotated box, for drawing debug overlays."""
    theta = math.radians(box.angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float64) * box.half
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    return local @ rot.T + np.array([box.cx, box.cy])
