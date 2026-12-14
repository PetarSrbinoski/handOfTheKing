"""Tickets 07-09: four-finger and L-shape swipe commands, as complete sessions.

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out). Screen directions: the camera x is mirrored
like the pointer, so a screen-left swipe moves the hand's image x positive.
"""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.model import SessionState
from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def _shortcuts(sink: RecordingInputSink) -> list[tuple[str, ...]]:
    return [a for o, a in sink.ops if o == "shortcut"]


# Up/down swipe combos per pose, so the pose-generic tests below cover both.
_UP_DOWN: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "four": (("win", "tab"), ("win", "d")),
    "l_shape": (("win", "up"), ("win", "down")),
}


def _arm_and_swipe(pose: str, dx: float, dy: float) -> tuple[RecordingInputSink, ControlSession]:
    """Arm, then move the hand in the swipe pose by (dx, dy) image units."""
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    hand = make_hand(pose)
    for i in range(5):
        session.on_frames(frame(shift(hand, dx * i / 4, dy * i / 4), t=t))
        t += 0.1
    return sink, session


def test_four_swipe_up_opens_task_view() -> None:
    sink, session = _arm_and_swipe("four", 0.0, -0.12)
    assert _shortcuts(sink) == [("win", "tab")]
    assert state_of(session) == SessionState.ARMED
    status = session.status()
    assert status.last_gesture == "swipe_up"
    assert status.last_action == "task_view"
    assert status.last_suppressed_reason is None


def test_four_swipe_down_shows_the_desktop() -> None:
    sink, session = _arm_and_swipe("four", 0.0, 0.12)
    assert _shortcuts(sink) == [("win", "d")]
    assert session.status().last_action == "show_desktop"


def test_four_swipe_sides_switch_virtual_desktops() -> None:
    sink, _ = _arm_and_swipe("four", 0.12, 0.0)  # screen left
    assert _shortcuts(sink) == [("win", "ctrl", "left")]
    sink, _ = _arm_and_swipe("four", -0.12, 0.0)  # screen right
    assert _shortcuts(sink) == [("win", "ctrl", "right")]


def test_l_shape_swipes_send_window_commands() -> None:
    cases = [
        ((0.0, 0.12), ("win", "down"), "minimize"),  # screen down
        ((0.0, -0.12), ("win", "up"), "maximize"),  # screen up
        ((0.12, 0.0), ("win", "left"), "snap_left"),  # screen left
        ((-0.12, 0.0), ("win", "right"), "snap_right"),  # screen right
    ]
    for (dx, dy), combo, action in cases:
        sink, session = _arm_and_swipe("l_shape", dx, dy)
        assert _shortcuts(sink) == [combo], (dx, dy)
        assert session.status().last_action == action


def test_swipe_fires_once_and_return_motion_is_ignored() -> None:
    for pose, (up, down) in _UP_DOWN.items():
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = 1.5
        hand = make_hand(pose)
        for i in range(5):  # swipe up
            session.on_frames(frame(shift(hand, 0.0, -0.03 * i), t=t))
            t += 0.1
        assert _shortcuts(sink) == [up], pose
        for i in range(3):  # travel farther up: a held swipe must not repeat
            session.on_frames(frame(shift(hand, 0.0, -0.12 - 0.03 * i), t=t))
            t += 0.1
        assert _shortcuts(sink) == [up], pose
        for i in range(5):  # return motion: must not fire the down action
            session.on_frames(frame(shift(hand, 0.0, -0.12 + 0.03 * i), t=t))
            t += 0.1
        assert _shortcuts(sink) == [up], pose
        session.on_frames(frame(make_hand("point"), t=t))  # leave the pose
        t += 0.1
        for i in range(5):  # fresh entry, swipe down
            session.on_frames(frame(shift(make_hand(pose), 0.0, 0.03 * i), t=t))
            t += 0.1
        assert _shortcuts(sink) == [up, down], pose


def test_swipe_entry_and_exit_do_not_click_or_move_pointer() -> None:
    for pose, (up, _down) in _UP_DOWN.items():
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = 1.5
        point = make_hand("point")
        session.on_frames(frame(point, t=t))
        t += 0.1
        moves_before = len(sink.moves())
        hand = make_hand(pose)
        for i in range(5):  # enter the pose, swipe up, leave again
            session.on_frames(frame(shift(hand, 0.0, -0.03 * i), t=t))
            t += 0.1
        session.on_frames(frame(shift(point, 0.0, -0.12), t=t))
        assert sink.count("press") == 0 and sink.count("release") == 0, pose
        assert _shortcuts(sink) == [up], pose
        assert len(sink.moves()) == moves_before  # swipe poses do not move the pointer


def test_swipe_poses_do_not_arm_or_disarm() -> None:
    for pose in _UP_DOWN:
        sink = RecordingInputSink()
        session = ControlSession(sink)
        t = 0.0
        for _ in range(15):  # a held swipe pose must not arm
            session.on_frames(frame(make_hand(pose), t=t))
            t += 0.1
        assert state_of(session) == SessionState.STANDBY, pose
        assert session.status().last_suppressed_reason == "not armed", pose
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = 1.5
        for _ in range(15):  # a held swipe pose must not disarm
            session.on_frames(frame(make_hand(pose), t=t))
            t += 0.1
        assert state_of(session) == SessionState.ARMED, pose
        assert _shortcuts(sink) == [], pose


def test_small_motion_below_threshold_does_not_fire() -> None:
    for pose in _UP_DOWN:
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = 1.5
        hand = make_hand(pose)
        for i in range(4):  # 0.045 total: below the 0.07 swipe threshold
            session.on_frames(frame(shift(hand, 0.0, -0.015 * i), t=t))
            t += 0.1
        assert _shortcuts(sink) == [], pose
        session.on_frames(frame(make_hand("point"), t=t))
        assert session.status().last_suppressed_reason == "swipe not committed", pose


def test_dominant_axis_decides_the_action() -> None:
    sink, _ = _arm_and_swipe("four", 0.03, -0.12)  # mostly up, slightly right
    assert _shortcuts(sink) == [("win", "tab")]


def test_tracking_loss_during_swipe_does_not_fire() -> None:
    for pose in _UP_DOWN:
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = 1.5
        hand = make_hand(pose)
        session.on_frames(frame(shift(hand, 0.0, -0.03), t=t))
        t += 0.1
        session.on_frames(frame(t=t))  # loss gap
        t += 0.1
        session.on_frames(frame(shift(hand, 0.0, -0.09), t=t))  # reacquired, same pose
        assert _shortcuts(sink) == [], pose