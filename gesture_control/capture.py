"""Camera capture + MediaPipe hand landmarks (Windows runtime).

cv2/mediapipe are imported lazily so the package imports and tests run on any
machine; only a real run needs them.
"""

from __future__ import annotations

import time
from typing import Any

from .model import Hand, HandFrame


class CameraUnavailable(Exception):
    pass


class HandTracker:
    def __init__(self, camera_index: int = 0, max_hands: int = 2) -> None:
        import cv2  # type: ignore[import-not-found]  # noqa: PLC0415 — lazy runtime dependency
        import mediapipe as mp  # type: ignore[import-not-found]  # noqa: PLC0415

        self._cv2: Any = cv2
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise CameraUnavailable(f"camera {camera_index} not available")
        # 640x480@30 is all the landmark models need; high-res capture only
        # costs decode and color-convert time per frame (measured ~2x the
        # frame budget on 720p webcams).
        cap.set(self._cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(self._cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(self._cv2.CAP_PROP_FPS, 30)
        self._cap = cap
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=max_hands, model_complexity=1
        )

    def read_bgr(self) -> Any | None:
        ok, bgr = self._cap.read()
        return bgr if ok else None

    def process(self, bgr: Any) -> HandFrame | None:
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)
        hands: list[Hand] = []
        if result.multi_hand_landmarks:
            for i, lms in enumerate(result.multi_hand_landmarks):
                handedness: str | None = None
                if result.multi_handedness and i < len(result.multi_handedness):
                    cls = result.multi_handedness[i].classification[0]
                    handedness = cls.label if cls.score >= 0.7 else None
                hands.append(
                    Hand(
                        landmarks=tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in lms.landmark),
                        handedness=handedness,
                    )
                )
        return HandFrame(hands=tuple(hands), timestamp=time.monotonic())

    def close(self) -> None:
        self._cap.release()
