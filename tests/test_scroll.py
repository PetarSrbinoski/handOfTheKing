"""Ticket 03: scroll pose scrolls both axes; fist freezes; recenter no-jump."""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.model import SessionState
from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def _scrolls(sink: RecordingInputSink) -> list[tuple[float, float]]:
    return [(a[0], a[1]) for o, a in sink.ops if o == "scroll"]


def test_scroll_pose_scrolls_both_axes_and_pointer_stays() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("scroll"), t=t))  # transition rebase
    t += 0.1
    hand = make_hand("scroll")
    for _ in range(4):  # diagonal motion
        hand = shift(hand, 0.02, 0.02)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    scrolls = _scrolls(sink)
    assert scrolls, "scroll pose with motion must scroll"
    assert all(dy != 0 and dx != 0 for dy, dx in scrolls)
    assert sink.moves() == [], "pointer must stay put while scrolling"
    assert state_of(session) == SessionState.ARMED


def test_stationary_scroll_pose_is_noop() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    for _ in range(4):
        session.on_frames(frame(make_hand("scroll"), t=t))
        t += 0.1
    assert _scrolls(sink) == []
    assert state_of(session) == SessionState.ARMED


def test_fist_freezes_pointer_without_disarming() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    hand = make_hand("fist")
    for _ in range(3):  # moving fist: freeze, no input, still armed
        hand = shift(hand, 0.03, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.moves() == [] and _scrolls(sink) == []
    assert state_of(session) == SessionState.ARMED


def test_return_from_fist_recents_without_jump() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    fist = make_hand("fist")
    for _ in range(3):  # hand travels while frozen
        fist = shift(fist, 0.04, 0.02)
        session.on_frames(frame(fist, t=t))
        t += 0.1
    moved = shift(fist, 0.05, 0.02)  # hand travels further while frozen
    session.on_frames(frame(moved, t=t))
    t += 0.1
    assert sink.moves() == []
    point = shift(make_hand("point"), 0.05, 0.02)
    session.on_frames(frame(point, t=t))  # return to point: recenter, inert
    t += 0.1
    assert sink.moves() == []
    session.on_frames(frame(shift(point, 0.05, 0.0), t=t))  # motion resumes
    t += 0.1
    assert sink.moves(), "pointer must follow after recenter"
    assert state_of(session) == SessionState.ARMED


def test_scroll_then_point_rebases_no_jump() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("scroll"), t=t))
    t += 0.1
    hand = make_hand("scroll")
    for _ in range(3):
        hand = shift(hand, 0.02, 0.02)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert _scrolls(sink)
    t += 0.1
    # Transition scroll -> point at a new position: first point frame inert.
    session.on_frames(frame(shift(make_hand("point"), 0.1, 0.05), t=t))
    t += 0.1
    assert sink.moves() == []
    session.on_frames(frame(shift(make_hand("point"), 0.1, 0.05), t=t))
    t += 0.1
    assert sink.moves() == []  # stationary at the new position
    session.on_frames(frame(shift(make_hand("point"), 0.15, 0.05), t=t))
    t += 0.1
    assert sink.moves()
