"""Ticket 01: relative pointer motion, Controlling Hand ownership."""

from __future__ import annotations

import pytest

from conftest import frame, make_hand, shift

from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink
from gesture_control.model import SessionState

from test_arming import armed_session, state_of


def test_pointing_moves_cursor_relatively_and_stationary_hand_is_steady() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    hand = make_hand("point")
    # First pointing frame after arming must not jump: rebase, no move.
    session.on_frames(frame(hand, t=t))
    t += 0.1
    assert sink.moves() == []
    # Move the hand right/down in image coords; cursor follows mirrored x.
    for i in range(6):  # EMA lag converges: last delta ~= raw step
        hand = shift(hand, 0.02, 0.01)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    moves = sink.moves()
    assert moves, "expected pointer movement"
    dx, dy = moves[-1]
    assert dx == pytest.approx(-0.02 * 2.0, abs=0.002)  # mirrored x
    assert dy == pytest.approx(0.01 * 2.0, abs=0.002)
    # Stationary hand: no further movement.
    before = len(sink.ops)
    for i in range(5):
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert len(sink.ops) == before


def test_unrelated_second_hand_cannot_take_over() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    right = make_hand("point", handedness="Right")
    left = make_hand("point", handedness="Left")
    # Controlling hand stationary; the other hand waves around.
    for i in range(10):
        moving = shift(left, 0.03 * (i % 2), 0.02)
        session.on_frames(frame(right, moving, t=t))
        t += 0.1
    assert sink.moves() == []
    assert state_of(session) == SessionState.ARMED


def test_finger_jitter_does_not_move_pointer() -> None:
    """Desk-test finding: raw landmark jitter crossed the deadzone and made
    clicks move the mouse; the EMA smoother must absorb it."""
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))  # baseline
    t += 0.1
    for i in range(10):  # +-0.6% alternating tremor
        hand = make_hand("point")
        if i % 2:
            hand = shift(hand, 0.006, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.moves() == []


def test_steady_drift_still_moves_after_smoothing() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    hand = make_hand("point")
    session.on_frames(frame(hand, t=t))
    t += 0.1
    for _ in range(6):  # deliberate 1%/frame drift
        hand = shift(hand, 0.01, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.moves()
