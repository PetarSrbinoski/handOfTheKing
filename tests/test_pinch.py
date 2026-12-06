"""Ticket 02: pinch tap = one click; pinch hold = drag; open hand = single release."""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.model import SessionState
from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def start_pinch(session: ControlSession, t: float, n: int = 2) -> float:
    for _ in range(n):
        session.on_frames(frame(make_hand("pinch"), t=t))
        t += 0.1
    return t


def test_pinch_tap_is_exactly_one_click() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = start_pinch(session, 1.5)
    assert sink.count("press") == 1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    assert sink.count("release") == 1
    assert sink.count("press") == 1  # no knock-off, no repeat


def test_pinch_hold_drags_and_open_hand_releases_once_at_endpoint() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = start_pinch(session, 1.5)
    assert sink.count("press") == 1
    hand = make_hand("pinch")
    for _ in range(3):
        hand = shift(hand, 0.02, 0.01)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.moves(), "pinch hold should drag the pointer"
    session.on_frames(frame(make_hand("open_palm"), t=t))
    assert sink.count("release") == 1
    assert sink.ops[-1][0] == "release"  # single release at the endpoint
    session.on_frames(frame(make_hand("open_palm"), t=t))  # keep holding open
    assert sink.count("press") == 1
    assert sink.count("release") == 1


def test_tracking_loss_during_pinch_releases_and_does_not_rearm() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = start_pinch(session, 1.5)
    assert sink.count("press") == 1
    for _ in range(6):  # controlling hand gone > loss timeout
        session.on_frames(frame(make_hand("point", handedness="Left"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    assert sink.count("release") == 1
    hand = make_hand("pinch")
    for _ in range(4):  # re-shown hand pinching and moving: must not press
        session.on_frames(frame(shift(hand, 0.02, 0.0), t=t))
        t += 0.1
    assert sink.count("press") == 1
    assert sink.count("release") == 1
    assert state_of(session) == SessionState.STANDBY


def test_pause_during_pinch_releases_once() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    start_pinch(session, 1.5)
    session.pause()
    assert sink.count("press") == 1
    assert sink.count("release") == 1


def test_shutdown_and_camera_error_during_pinch_release_once() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    start_pinch(session, 1.5)
    session.shutdown()
    assert sink.count("release") == 1
    session.on_camera_error()  # closed session: no further input, no double release
    assert sink.count("release") == 1
