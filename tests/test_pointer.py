"""Ticket 01: relative pointer motion, Controlling Hand ownership."""

from __future__ import annotations

import pytest

from conftest import frame, make_hand, shift

from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink
from gesture_control.model import Hand, SessionState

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
    for _ in range(6):  # EMA lag converges: last delta ~= raw step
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


def test_cursor_does_not_continue_old_direction_after_a_stop() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    point = make_hand("point")
    stopped = shift(point, 0.02, 0)
    session.on_frames(frame(point, t=1.5))
    session.on_frames(frame(stopped, t=1.54))
    assert sink.moves() and sink.moves()[-1][0] < 0
    session.on_frames(frame(stopped, t=1.58))
    count = len(sink.moves())
    session.on_frames(frame(shift(point, 0.018, 0), t=1.62))
    assert all(dx >= 0 for dx, _ in sink.moves()[count:])  # reverse or stay put
    session.on_frames(frame(shift(point, -0.01, 0), t=1.66))
    assert sink.moves()[-1][0] > 0  # mirrored x, follows deliberate reversal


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
    """Noise around a stationary hand should not move the cursor."""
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


def test_slow_steady_motion_is_not_batched_into_jumps() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    hand = make_hand("point")
    for i in range(31):
        session.on_frames(frame(shift(hand, i * 0.0012, 0.0), t=1.5 + i / 30))
    moves = sink.moves()
    assert len(moves) >= 24  # moves most frames, not once per accumulated deadzone
    assert all(0 < -dx <= 0.003 for dx, _ in moves)


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_slow_aiming_uses_lower_gain_at_different_frame_rates(fps: int) -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    point = make_hand("point")
    for i in range(fps + 1):
        session.on_frames(frame(shift(point, i * 0.036 / fps, 0), t=1.5 + i / fps))
    travel = sum(-dx for dx, _ in sink.moves())
    assert 0.024 < travel < 0.041  # less than half a tenth of the screen at fine-aim speed


def test_finger_curl_does_not_move_pointer_during_pinch() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    pinch = make_hand("pinch")
    fingers_shifted = list(pinch.landmarks)
    for i in (4, 8):  # closing the pinch further, without moving the palm
        x, y, z = fingers_shifted[i]
        fingers_shifted[i] = (x, y + 0.025, z)
    session.on_frames(frame(pinch, t=1.5))
    session.on_frames(frame(Hand(tuple(fingers_shifted), pinch.handedness), t=1.54))
    session.on_frames(frame(make_hand("point"), t=1.58))
    assert sink.count("press") == sink.count("release") == 1
    assert sink.moves() == []
