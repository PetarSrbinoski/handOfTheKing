"""Entry point: wires capture, session, sink, and debug view.

Run on the Windows desk machine:  python -m gesture_control.app
Keys: p = pause, r = resume, q = quit.
"""

from __future__ import annotations

from . import poses
from .model import SessionState
from .session import ControlSession
from .view import DebugView


def bgr_time() -> float:
    import time

    return time.monotonic()


def main(camera_index: int = 0) -> int:
    from .capture import CameraUnavailable, HandTracker  # noqa: PLC0415
    from .sinks import WindowsInputSink  # noqa: PLC0415

    session = ControlSession(WindowsInputSink())
    tracker: HandTracker | None = None
    camera_ok = True

    def close_tracker() -> None:
        nonlocal tracker, camera_ok
        if tracker is not None:
            tracker.close()
            tracker = None
        camera_ok = False

    def open_tracker() -> None:
        nonlocal tracker, camera_ok
        if tracker is None:
            try:
                tracker = HandTracker(camera_index)
                camera_ok = True
            except CameraUnavailable:
                on_camera_error()

    def on_camera_error() -> None:
        close_tracker()
        session.on_camera_error()

    def on_pause() -> None:
        session.pause()  # pausing closes the camera, not just the state
        close_tracker()

    def on_resume() -> None:
        open_tracker()  # open the device first; only then claim it recovered
        if not camera_ok:
            return
        if session.state is SessionState.PAUSED:
            session.resume()
        else:
            session.on_camera_recovered()

    def on_quit() -> None:
        session.shutdown()
        close_tracker()
        view.root.destroy()

    try:
        tracker = HandTracker(camera_index)
    except CameraUnavailable:
        on_camera_error()

    view = DebugView(
        on_pause=on_pause,
        on_resume=on_resume,
        on_close_view=lambda: view.hide(),
        on_quit=on_quit,
    )

    def tick() -> None:
        bgr = None
        hand_landmarks = None
        if tracker is not None and camera_ok:
            bgr = tracker.read_bgr()
            if bgr is None:
                on_camera_error()
            else:
                hf = tracker.process(bgr)
                if hf is not None:
                    # Select the hand the session would see BEFORE it mutates.
                    hand = poses.hand_of(hf.hands, session.status().controlling_hand)
                    session.on_frames(hf)
                    if hand is not None:
                        hand_landmarks = list(hand.landmarks)
        view.render(session.status(now=bgr_time()), bgr, hand_landmarks, camera_ok)
        view.root.after(15, tick)

    view.root.after(15, tick)
    view.run_forever()
    close_tracker()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
