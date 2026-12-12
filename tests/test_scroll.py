"""Held two-finger orientation scrolls; pinky-up centers the cursor; pointing rebases."""

from __future__ import annotations

import math

import pytest

from conftest import frame, make_hand, shift

from gesture_control.model import Hand, SessionState
from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def _scrolls(sink: RecordingInputSink) -> list[tuple[float, float]]:
    return [(a[0], a[1]) for o, a in sink.ops if o == "scroll"]


def _aim(degrees: int) -> Hand:
    hand = make_hand("scroll")
    x0, y0, _ = hand.landmarks[0]
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    landmarks = tuple(
        (x0 + c * (x - x0) - s * (y - y0), y0 + s * (x - x0) + c * (y - y0), z)
        for x, y, z in hand.landmarks
    )
    return Hand(landmarks, hand.handedness)


@pytest.mark.parametrize(("degrees", "wheel"), [(0, (1, 0)), (180, (-1, 0)), (90, (0, -1))])
@pytest.mark.parametrize("fps", [15, 30])
def test_held_scroll_direction_repeats_without_moving_pointer(
    degrees: int, wheel: tuple[int, int], fps: int,
) -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    hand = _aim(degrees)
    for i in range(2 * fps + 1):
        session.on_frames(frame(hand, t=1.5 + i / fps))
    scrolls = _scrolls(sink)
    assert 7 <= len(scrolls) <= 8  # four detents/sec for two seconds (rounding at the boundary)
    assert all(steps == wheel for steps in scrolls)
    assert sink.moves() == []
    assert state_of(session) == SessionState.ARMED


def test_sideways_wobble_does_not_interrupt_vertical_scroll() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    hands = _aim(29), _aim(31)  # straddles the horizontal cutoff
    for i in range(61):
        session.on_frames(frame(hands[i % 2], t=1.5 + i / 30))
    steps = _scrolls(sink)
    assert 7 <= len(steps) <= 8
    assert all(step == (1, 0) for step in steps)


def test_scroll_does_not_accumulate_time_during_loss_or_stall() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    up = _aim(0)
    session.on_frames(frame(up, t=1.5))
    session.on_frames(frame(up, t=1.67))  # partial step
    session.on_frames(frame(t=1.7))
    session.on_frames(frame(up, t=1.95))  # reacquired within the loss timeout
    assert _scrolls(sink) == []
    session.on_frames(frame(up, t=3.0))  # stalled pipeline must not catch up
    assert _scrolls(sink) == []
    for i in range(1, 13):
        session.on_frames(frame(up, t=3.0 + i / 30))
    assert _scrolls(sink) == [(1, 0)]


def test_scroll_reversal_discards_partial_step() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    up, down = _aim(0), _aim(180)
    for i in range(7):
        session.on_frames(frame(up, t=1.5 + i / 30))
    assert _scrolls(sink) == []
    for i in range(10):
        session.on_frames(frame(down, t=1.75 + i / 30))
    assert _scrolls(sink) == [(-1, 0)]


def test_pinky_centers_cursor_once_without_disarming() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    hand = make_hand("pinky")
    for _ in range(3):  # moving pinky-up: one warp, no pointer motion, still armed
        hand = shift(hand, 0.03, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert sink.count("center") == 1  # a held pose does not repeat the warp
    assert sink.moves() == [] and _scrolls(sink) == []
    assert state_of(session) == SessionState.ARMED


def test_pinky_releases_a_held_button_before_centering() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))  # press
    t += 0.1
    session.on_frames(frame(make_hand("pinky"), t=t))  # gap 0.462: hysteresis releases
    assert sink.count("release") == 1
    t += 0.1
    session.on_frames(frame(make_hand("pinky"), t=t))  # next pinky frame warps
    assert sink.count("center") == 1
    assert sink.count("press") == 1  # no extra click


def test_return_from_pinky_recents_without_jump() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    pinky = make_hand("pinky")
    for _ in range(3):  # hand travels while the cursor is centered
        pinky = shift(pinky, 0.04, 0.02)
        session.on_frames(frame(pinky, t=t))
        t += 0.1
    assert sink.count("center") == 1
    moved = shift(pinky, 0.05, 0.02)  # hand travels further; cursor stays centered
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
    for _ in range(12):
        session.on_frames(frame(make_hand("scroll"), t=t))
        t += 1 / 30
    assert _scrolls(sink)
    count = len(_scrolls(sink))
    # Transition scroll -> point at a new position: first point frame inert.
    session.on_frames(frame(shift(make_hand("point"), 0.1, 0.05), t=t))
    t += 0.1
    assert sink.moves() == []
    session.on_frames(frame(shift(make_hand("point"), 0.1, 0.05), t=t))
    t += 0.1
    assert sink.moves() == []  # stationary at the new position
    session.on_frames(frame(shift(make_hand("point"), 0.15, 0.05), t=t))
    assert sink.moves()
    assert len(_scrolls(sink)) == count
