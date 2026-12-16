"""Ticket 16: three-fingers-up pose opens Flow Launcher (Alt+Space, once per entry).

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out), per the spec's single test boundary.
"""

from __future__ import annotations

from conftest import frame, make_hand

from gesture_control.poses import classify
from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink
from test_arming import armed_session


def feed(session: ControlSession, pose: str, seconds: float, t: float) -> float:
    """Feed one pose for `seconds` at 10 FPS; return the next timestamp."""
    step = 0.1
    for _ in range(int(round(seconds / step))):
        session.on_frames(frame(make_hand(pose), t=t))
        t += step
    return t


def test_launcher_pose_classifies_as_launcher_not_pinch_or_right_click() -> None:
    assert classify(make_hand("launcher").landmarks) == "launcher"
    assert classify(make_hand("pinch").landmarks) == "pinch"
    assert classify(make_hand("right_click").landmarks) == "right_click"


def test_launcher_pose_fires_alt_space_once_per_entry() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "launcher", 0.5, 0.0)
    shortcuts = [args for op, args in sink.ops if op == "shortcut"]
    assert shortcuts == [("alt", "space")]  # held pose does not repeat
    t = feed(session, "point", 0.3, t)  # leave the pose
    t = feed(session, "launcher", 0.3, t)  # re-enter fires again
    shortcuts = [args for op, args in sink.ops if op == "shortcut"]
    assert shortcuts == [("alt", "space"), ("alt", "space")]


def test_launcher_entry_and_exit_send_no_click_or_drag() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "launcher", 0.4, 0.0)
    t = feed(session, "point", 0.4, t)
    assert not [op for op, _ in sink.ops if op in ("press", "release", "right_click")]
    assert not [op for op, _ in sink.ops if op == "move"]


def test_launcher_pose_does_not_fire_while_standby() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    feed(session, "launcher", 0.5, 0.0)
    assert not [op for op, _ in sink.ops if op == "shortcut"]