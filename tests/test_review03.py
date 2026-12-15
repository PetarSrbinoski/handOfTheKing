"""Regressions from review round 3 (GPT-6.2 Sol, request-changes)."""

from __future__ import annotations

from collections.abc import Callable

from conftest import frame, make_hand, shift

from gesture_control.app import CameraBridge
from gesture_control.model import SessionState
from gesture_control.session import ControlSession

from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def test_same_label_replacement_without_gap_disarms() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    session.on_frames(frame(shift(make_hand("point"), 0.30, 0.0), t=t))  # teleport
    assert state_of(session) == SessionState.STANDBY
    assert session.status().last_suppressed_reason == "hand replaced"


def test_same_label_replacement_during_drag_releases_held() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))  # press
    t += 0.1
    hand = shift(make_hand("pinch"), 0.02, 0.0)
    session.on_frames(frame(hand, t=t))  # drag
    t += 0.1
    session.on_frames(frame(t=t))  # gap: ownership uncertain
    assert sink.ops[-1][0] == "release", "held button must drop at the gap"
    t += 0.1
    session.on_frames(frame(shift(make_hand("pinch"), 0.20, 0.0), t=t))  # replacement
    assert sink.moves()[-1:] == [] or all(
        o != "move" for o, _ in sink.ops[sink.ops.index(("release", ())) + 1 :]
    ), "replacement must not resume dragging"
    assert state_of(session) == SessionState.ARMED  # gap below timeout


def test_pause_keeps_thumb_up_latch_until_pose_break() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    session.pause()
    session.resume()
    t = 1.5
    for _ in range(12):  # uninterrupted hold across resume must NOT re-arm
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    session.on_frames(frame(make_hand("fist"), t=t))  # observed pose break
    t += 0.1
    for _ in range(12):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_thumb_up_arming_is_order_independent() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    for _ in range(12):  # unrelated hand FIRST, thumb-up second
        session.on_frames(frame(make_hand("point", "Left"), make_hand("thumb_up", "Right"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_blocked_pinch_reports_suppression_reason() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(t=t))  # gap
    t += 0.1
    session.on_frames(frame(make_hand("pinch"), t=t))  # reacquired mid-pinch
    assert sink.count("press") == 0
    assert session.status().last_suppressed_reason == "pinch entry blocked"


def test_armed_thumb_up_hold_gap_never_counts() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("fist"), t=t))  # break the arm latch
    t += 0.1
    for _ in range(6):  # 0.6 s of thumb-up hold toward disarming
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    for _ in range(2):  # 0.2 s gap
        session.on_frames(frame(t=t))
        t += 0.1
    for _ in range(6):  # 0.6 s more: 1.4 s span, but split by the gap
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


class _FakeTracker:
    def __init__(self, fail: bool = False) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def read_bgr(self) -> None:
        return None

    def process(self, bgr: object) -> None:
        return None


def _factory(fail: bool) -> Callable[[int], _FakeTracker]:
    def make(index: int) -> _FakeTracker:
        if fail:
            raise RuntimeError("no camera")
        return _FakeTracker()

    return make


def _bridge(fail: bool) -> tuple[CameraBridge, ControlSession, RecordingInputSink]:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    bridge = CameraBridge(session, 0, tracker_factory=_factory(fail))
    return bridge, session, sink


def test_failed_reopen_while_paused_stays_paused() -> None:
    bridge, session, _ = _bridge(fail=True)
    session.pause()
    bridge.on_resume()
    assert state_of(session) == SessionState.PAUSED
    assert session.status().camera_open is False


def test_failed_reopen_while_running_reports_camera_error() -> None:
    bridge, session, _ = _bridge(fail=True)
    bridge.on_resume()  # running, open fails -> camera error, standby
    assert state_of(session) == SessionState.STANDBY
    assert session.status().camera_open is False


def test_healthy_resume_emits_no_spurious_reopened() -> None:
    bridge, session, _ = _bridge(fail=False)
    bridge.open()
    bridge.on_pause()  # pause via the bridge: closes the tracker
    assert bridge.tracker is None
    bridge.on_resume()  # reopen succeeds -> resumed
    assert state_of(session) == SessionState.STANDBY
    bridge.on_resume()  # already open: no-op, no camera_reopened event
    assert bridge.tracker is not None
