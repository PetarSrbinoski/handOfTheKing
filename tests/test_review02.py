"""Regressions from review round 2 (GPT-6.2 Sol, request-changes)."""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.model import SessionState
from gesture_control.session import ControlSession

from gesture_control.sinks import RecordingInputSink

from test_arming import armed_session, state_of


def test_pause_clears_stale_loss_deadline() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(t=t))  # one missing frame starts the loss clock
    session.pause()
    session.resume()
    t += 0.1
    for _ in range(12):  # fresh 1.2 s thumb-up hold must arm cleanly
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED
    session.on_frames(frame(make_hand("point"), t=t))  # transition rebase: no action
    session.on_frames(frame(shift(make_hand("point"), 0.05, 0.0), t=t + 0.1))
    assert sink.moves() and state_of(session) == SessionState.ARMED


def test_reacquired_pinch_does_not_press_without_fresh_entry() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    session.on_frames(frame(t=t))  # gap: hand lost
    t += 0.2
    session.on_frames(frame(make_hand("pinch"), t=t))  # reacquired mid-pinch
    assert sink.count("press") == 0
    t += 0.1
    session.on_frames(frame(make_hand("fist"), t=t))  # pose break clears the block
    t += 0.1
    session.on_frames(frame(make_hand("pinch"), t=t))  # fresh entry presses
    assert sink.count("press") == 1


def test_two_palms_are_ambiguous_and_never_arm() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    for _ in range(16):  # two palms trade places far past the hold duration
        session.on_frames(frame(make_hand("open_palm", "Right"), make_hand("open_palm", "Left"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY


def test_alternating_palm_labels_never_arm() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    for _ in range(16):  # spans well past arming_hold_s
        label = "Right" if _ % 2 == 0 else "Left"
        session.on_frames(frame(make_hand("open_palm", label), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY


def test_tracking_gap_inside_hold_never_accrues() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    for _ in range(6):  # 0.6 s of palm
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    for _ in range(2):  # 0.2 s gap
        session.on_frames(frame(t=t))
        t += 0.1
    for _ in range(6):  # 0.6 s more: total span 1.4 s > hold, but split
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY


def test_suppression_clears_on_successful_action() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    session.on_frames(frame(make_hand("point"), t=0.0))
    assert session.status().last_suppressed_reason == "not armed"
    t = 0.1
    for _ in range(12):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED
    session.on_frames(frame(make_hand("point"), t=t))  # transition rebase: no action
    session.on_frames(frame(shift(make_hand("point"), 0.05, 0.0), t=t + 0.1))
    assert session.status().last_suppressed_reason is None
