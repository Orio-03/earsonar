"""Camera source.

Frames are read at the configured rate rather than as fast as possible: inference
costs ~8 ms and confirmation windows are measured in seconds, so 8 fps is ample and
keeps CPU use low on an all-day background process.
"""

from __future__ import annotations

import logging
import time

import cv2

from ..errors import CameraUnavailable

log = logging.getLogger(__name__)


class CameraSource:
    """Context manager over cv2.VideoCapture that survives transient failures.

    A camera grabbed exclusively by a video-call app is the common case; that must
    surface as "no frames" (which the decision layer turns into UNKNOWN and holds)
    rather than crashing the process.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        *,
        target_fps: float = 8.0,
        max_consecutive_failures: int = 30,
        reopen_delay_s: float = 15.0,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.min_interval = 1.0 / target_fps if target_fps > 0 else 0.0
        self.max_consecutive_failures = max_consecutive_failures
        self.reopen_delay_s = reopen_delay_s
        self._cap: cv2.VideoCapture | None = None
        self._failures = 0
        self._last_read = 0.0
        self._last_reopen = 0.0
        self.actual_size: tuple[int, int] = (0, 0)

    # --- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        # CAP_DSHOW avoids the multi-second MSMF startup delay on Windows.
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            raise CameraUnavailable(
                f"camera index {self.index} would not open. "
                "Is it unplugged, or exclusively held by another app?"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # The driver may ignore the request, so record what we actually got.
        self.actual_size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._cap = cap
        self._failures = 0
        log.info("camera %d opened at %dx%d", self.index, *self.actual_size)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> CameraSource:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # --- reading -----------------------------------------------------------

    def read(self):
        """Return the next frame, or None if one is not currently available.

        None is a normal condition, not an error -- callers translate it into an
        abstaining observation.
        """
        self._throttle()

        if self._cap is None:
            if time.monotonic() - self._last_reopen < self.reopen_delay_s:
                return None
            self._last_reopen = time.monotonic()
            try:
                self.open()
            except CameraUnavailable as e:
                log.warning("camera reopen failed: %s", e)
                return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures >= self.max_consecutive_failures:
                log.warning(
                    "camera produced %d consecutive bad reads; closing and will retry in %.0fs",
                    self._failures,
                    self.reopen_delay_s,
                )
                self.close()
                self._last_reopen = time.monotonic()
            return None

        self._failures = 0
        return frame

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_read
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_read = time.monotonic()
