"""Entry point: wires capture, session, sink, and debug view.

Run on the Windows desk machine:  python -m gesture_control.app
Keys: p = pause, r = resume, q = quit.
"""

from __future__ import annotations

from .session import ControlSession
from .view import DebugView


def main(camera_index: int = 0) -> int:
    from .capture import CameraUnavailable, HandTracker  # noqa: PLC0415
    from .sinks import WindowsInputSink  # noqa: PLC0415

    session = ControlSession(WindowsInputSink())
    tracker: HandTracker | None = None
    camera_ok = True

    def on_camera_error() -> None:
        nonlocal camera_ok
        camera_ok = False
        session.on_camera_error()

    try:
        tracker = HandTracker(camera_index)
    except CameraUnavailable:
        on_camera_error()

    view = DebugView(
        on_pause=lambda: session.pause(),
        on_resume=lambda: session.resume(),
        on_close=lambda: session.shutdown(),
    )

    def tick() -> None:
        nonlocal camera_ok
        bgr = None
        hand_landmarks = None
        if tracker is not None and camera_ok:
            bgr = tracker.read_bgr()
            if bgr is None:
                on_camera_error()
            else:
                hf = tracker.process(bgr)
                if hf is not None:
                    session.on_frames(hf)
                    hand = next((h for h in hf.hands if h.handedness), None)
                    if hand is not None:
                        hand_landmarks = list(hand.landmarks)
        view.render(session.status(), bgr, hand_landmarks, camera_ok)
        view.root.after(15, tick)

    view.root.after(15, tick)
    view.run_forever()
    if tracker is not None:
        tracker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
