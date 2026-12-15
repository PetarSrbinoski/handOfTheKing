"""Ticket 01: arming and pointer control, exercised as complete sessions.

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out), per the spec's single test boundary.
"""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.session import ControlSession, SessionConfig
from gesture_control.sinks import InputSink, RecordingInputSink
from gesture_control.model import SessionState


def state_of(session: ControlSession) -> SessionState:
    return session.state


def armed_session(sink: InputSink, config: SessionConfig | None = None) -> ControlSession:
    session = ControlSession(sink, config)
    t = 0.0
    # A sustained thumb-up hold arms control (initial trial: ~1 s).
    for i in range(15):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED
    return session


def test_sustained_thumb_up_hold_arms_once_with_confirmation_before_input() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    events = []
    for i in range(15):  # 1.5 s of thumb-up hold at 10 FPS
        events += session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED
    assert sum(1 for e in events if e.kind == "armed") == 1
    # Confirmation precedes any pointer input.
    kinds = [e.kind for e in events]
    assert "armed" in kinds
    assert not sink.ops  # arming itself sends no input


def test_short_wave_and_ordinary_motion_do_not_arm_or_emit_input() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    t = 0.0
    # Brief 0.3 s thumb-up wave, then ordinary pointing motion: nothing happens.
    for i in range(3):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    for i in range(20):
        hand = shift(make_hand("point"), dx=0.01 * (i % 2), dy=0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    assert sink.ops == []


def test_fresh_thumb_up_hold_disarms_once_and_continuous_hold_does_not() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    # Continuous hold after arming must not toggle again (latch).
    for i in range(15):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED
    # Leave the pose, then a fresh hold disarms exactly once.
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    for i in range(15):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY


def test_losing_controlling_hand_disarms_and_reacquire_does_not_auto_arm() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    left = make_hand("point", handedness="Left")
    for i in range(8):  # 0.8 s > loss timeout: only the wrong hand present
        session.on_frames(frame(left, t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    # Re-shown controlling hand moving must not produce input, nor auto-arm.
    right = make_hand("point", handedness="Right")
    for i in range(5):
        session.on_frames(frame(shift(right, 0.02, 0.0), t=t))
        t += 0.1
    assert sink.moves() == []
    assert state_of(session) == SessionState.STANDBY
    # A fresh sustained thumb-up hold can arm again.
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    for i in range(12):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_pause_closes_camera_blocks_arming_and_resume_returns_to_standby() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    events = session.pause()
    assert state_of(session) == SessionState.PAUSED
    assert [e.kind for e in events] == ["paused", "camera_closed"]
    assert session.status().camera_open is False
    t = 3.0
    for i in range(15):  # thumb-up hold while paused must not arm
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.PAUSED
    session.resume()
    assert state_of(session) == SessionState.STANDBY
    assert session.status().camera_open is True
    session.on_frames(frame(make_hand("point"), t=t))
    t += 0.1
    for i in range(12):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_camera_error_disarms_and_recovery_requires_fresh_arming() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    events = session.on_camera_error()
    assert state_of(session) == SessionState.STANDBY
    assert "camera_error" in [e.kind for e in events]
    assert session.status().camera_open is False
    session.on_camera_recovered()
    t = 3.0
    session.on_frames(frame(make_hand("point"), t=t))  # breaks the latch
    t += 0.1
    for i in range(12):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_shutdown_releases_and_stops() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    session.shutdown()
    assert session.on_frames(frame(make_hand("thumb_up"), t=5.0)) == []
    assert session.state is not SessionState.ARMED


def test_status_reports_state_camera_and_arming_progress() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    report = session.status(now=0.0)
    assert report.state == SessionState.STANDBY
    assert report.camera_open is True
    t = 0.0
    for i in range(6):  # 0.5 s into a 1 s hold
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    report = session.status(now=t)
    assert 0.0 < report.arming_progress < 1.0
    for i in range(8):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    report = session.status(now=t)
    assert report.state == SessionState.ARMED
    assert report.controlling_hand == "Right"
    assert any(e.kind == "armed" for e in report.recent_events)
