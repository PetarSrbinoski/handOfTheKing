"""Entry point: wires capture, session, sink, and debug view.

Run on the Windows desk machine:  python -m gesture_control.app
Keys: p = pause, r = resume, q = quit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import poses
from .model import SessionState
from .session import ControlSession
from .view import DebugView


def bgr_time() -> float:
    import time

    return time.monotonic()


class CameraBridge:
    """Owns the webcam device; keeps the session's camera flag honest.

    `tracker_factory` is injectable for tests; default imports capture lazily.
    """

    def __init__(
        self,
        session: ControlSession,
        camera_index: int = 0,
        tracker_factory: Callable[[int], Any] | None = None,
    ) -> None:
        self._session = session
        self._index = camera_index
        self._factory = tracker_factory
        self.tracker: Any = None
        self.camera_ok = False

    def open(self) -> bool:
        if self.tracker is not None and self.camera_ok:
            return True  # already open: nothing to do, no event
        try:
            factory = self._factory
            if factory is None:
                from .capture import HandTracker  # noqa: PLC0415

                factory = HandTracker
            self.tracker = factory(self._index)
            self.camera_ok = True
            return True
        except Exception:  # CameraUnavailable and friends
            self.close()
            return False

    def close(self) -> None:
        tracker, self.tracker = self.tracker, None
        self.camera_ok = False
        if tracker is not None:
            try:
                tracker.close()
            except Exception:
                pass  # teardown failure must not strand session cleanup

    def read_bgr(self) -> Any | None:
        if self.tracker is None or not self.camera_ok:
            return None
        return self.tracker.read_bgr()

    def on_pause(self) -> None:
        self._session.pause()  # pausing closes the camera, not just the state
        self.close()

    def on_resume(self) -> None:
        was_open = self.tracker is not None and self.camera_ok
        if not self.open():
            # A failed reopen while paused keeps the session paused.
            if self._session.state is not SessionState.PAUSED:
                self._session.on_camera_error()
            return
        if self._session.state is SessionState.PAUSED:
            self._session.resume(reopened=not was_open)
        # Running with a healthy camera: no-op, no spurious reopen event.

    def on_read_failure(self) -> None:
        try:
            if self._session.state is not SessionState.PAUSED:
                self._session.on_camera_error()
        finally:
            self.close()

    def on_quit(self) -> None:
        try:
            self._session.shutdown()
        finally:
            self.close()


def main(camera_index: int = 0) -> int:
    from .sinks import WindowsInputSink  # noqa: PLC0415

    sink = WindowsInputSink()
    session = ControlSession(sink)
    bridge = CameraBridge(session, camera_index)
    bridge.open()
    if not bridge.camera_ok and session.state is not SessionState.PAUSED:
        session.on_camera_error()

    def on_quit() -> None:
        bridge.on_quit()
        view.root.destroy()

    view = DebugView(
        on_pause=bridge.on_pause,
        on_resume=bridge.on_resume,
        on_close_view=lambda: view.hide(),
        on_quit=on_quit,
    )

    def tick() -> None:
        started = bgr_time()
        try:
            sink.check_motion()
            bgr = bridge.read_bgr()
            sink.check_motion()
            hand_landmarks = None
            if bgr is None and bridge.tracker is not None:
                bridge.on_read_failure()
            elif bgr is not None and bridge.tracker is not None:
                hf = bridge.tracker.process(bgr)
                sink.check_motion()
                if hf is not None:
                    # Select the hand the session would see BEFORE it mutates.
                    ctrl = session.status().controlling_hand
                    hand = poses.hand_of(hf.hands, ctrl)
                    if hand is None and ctrl is None:
                        hand = poses.standby_hand(hf.hands)
                    session.on_frames(hf)
                    if hand is not None:
                        hand_landmarks = list(hand.landmarks)
            view.render(session.status(now=bgr_time()), bgr, hand_landmarks, bridge.camera_ok)
        except Exception:
            # Backend failures route through the same cleanup as a failed
            # read: held button released, camera error reported, loop alive.
            bridge.on_read_failure()
        # Don't add a full delay on top of camera read, inference, and rendering.
        elapsed_ms = int((bgr_time() - started) * 1000)
        delay = max(1, 15 - elapsed_ms) if session.state is SessionState.ARMED else 100
        view.root.after(delay, tick)

    view.root.after(15, tick)
    try:
        view.run_forever()
    finally:
        try:
            bridge.on_quit()
        finally:
            sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
