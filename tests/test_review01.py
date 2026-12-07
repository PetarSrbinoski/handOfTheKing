"""Regressions from the ticket 01 review (GPT-6.2 Sol, request-changes)."""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.model import SessionState
from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def test_duplicate_same_label_hands_cannot_control() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    for _ in range(6):  # two detections labeled Right: ambiguous, not control
        session.on_frames(
            frame(make_hand("point"), make_hand("point", handedness="Right"), t=t)
        )
        t += 0.1
    assert sink.moves() == []
    assert state_of(session) == SessionState.STANDBY


def test_palm_hold_is_tied_to_one_continuously_tracked_hand() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    for _ in range(5):  # Right palm, then Left palm, then Right palm: no full hold
        session.on_frames(frame(make_hand("open_palm", handedness="Right"), t=t))
        t += 0.1
        session.on_frames(frame(make_hand("open_palm", handedness="Left"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY


def test_tracking_gap_does_not_extend_or_count_toward_hold() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    # Start a palm hold (armed state, fresh hold toward disarming).
    for _ in range(3):
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    for _ in range(3):  # 0.3 s gap < loss timeout: hand missing
        session.on_frames(frame(t=t))
        t += 0.1
    for _ in range(3):  # hold restarts; the gap must not complete the hold
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_reacquire_after_deadline_disarms_without_input() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    session.on_frames(frame(t=t))  # one missing frame starts the loss clock
    t += 0.5
    session.on_frames(frame(shift(make_hand("point"), 0.05, 0.0), t=t))
    assert state_of(session) == SessionState.STANDBY
    assert sink.moves() == []


def test_first_point_frame_after_reposition_does_not_jump() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(shift(make_hand("point"), 0.15, 0.1), t=t))
    assert sink.moves() == [], "pose change must rebase, not translate"
    session.on_frames(frame(shift(make_hand("point"), 0.15, 0.1), t=t + 0.1))
    assert sink.moves() == []  # still stationary at the new position


def test_slow_steady_motion_accumulates_instead_of_dropping() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    hand = make_hand("point")
    for _ in range(4):  # steps below the deadzone individually
        hand = shift(hand, 0.004, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.moves(), "sub-deadzone steps must accumulate into movement"


def test_standby_recognized_gesture_reports_suppression() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    session.on_frames(frame(make_hand("point"), t=0.0))
    assert session.status().last_suppressed_reason == "not armed"
