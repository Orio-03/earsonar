"""Face landmark detection.

Uses the MediaPipe Tasks FaceLandmarker in VIDEO mode rather than the legacy
`mp.solutions.face_mesh`, because it returns the 4x4 facial transformation matrix
directly. Ear cropping needs head yaw/pitch/roll, and the legacy API would force a
hand-rolled solvePnP against a canonical model.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .. import paths
from ..errors import ModelNotFound
from .geometry import HeadPose, head_pose_from_matrix, landmarks_to_pixels

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceObservation:
    """One frame's worth of face geometry, already in image pixels."""

    points: np.ndarray  # (478, 2)
    pose: HeadPose
    frame_size: tuple[int, int]  # (width, height)


class FaceTracker:
    def __init__(self, model_path=None, *, num_faces: int = 1) -> None:
        self.model_path = model_path or paths.face_landmarker_asset()
        if not self.model_path.exists():
            raise ModelNotFound(
                f"face landmarker asset missing at {self.model_path}. "
                "It ships in the repo's assets/ directory."
            )
        self.num_faces = num_faces
        self._landmarker = None
        self._t0 = time.monotonic()

    # --- lifecycle ---------------------------------------------------------

    def open(self) -> FaceTracker:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.num_faces,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        return self

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceTracker:
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # --- detection ---------------------------------------------------------

    def detect(self, frame_bgr) -> FaceObservation | None:
        """Detect the face in one BGR frame. None means no face was found."""
        if self._landmarker is None:
            raise RuntimeError("FaceTracker.open() must be called before detect()")

        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires monotonically increasing timestamps.
        timestamp_ms = int((time.monotonic() - self._t0) * 1000)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None

        height, width = frame_bgr.shape[:2]
        points = landmarks_to_pixels(result.face_landmarks[0], width, height)

        if not result.facial_transformation_matrixes:
            # Without a pose matrix the ear gating is unreliable, so treat the
            # frame as unusable rather than guessing.
            log.debug("face found but no transformation matrix; skipping frame")
            return None
        pose = head_pose_from_matrix(result.facial_transformation_matrixes[0])

        return FaceObservation(points=points, pose=pose, frame_size=(width, height))
