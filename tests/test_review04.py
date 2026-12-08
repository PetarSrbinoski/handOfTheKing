"""Regressions from review round 4 (GPT-6.2 Sol, request-changes)."""

from __future__ import annotations

from conftest import frame, make_hand, shift

from gesture_control.app import CameraBridge
from gesture_control.model import Hand, SessionState

from gesture_control.sinks import RecordingInputSink, WheelAccumulator

from test_arming import armed_session, state_of
from test_review03 import _factory


def test_reacquire_after_gap_with_far_jump_disarms() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(t=t))  # one missing frame starts the loss clock
    t += 0.1
    session.on_frames(frame(shift(make_hand("point"), 0.30, 0.0), t=t))  # far return
    assert state_of(session) == SessionState.STANDBY
    assert session.status().last_suppressed_reason == "hand replaced"
    assert sink.moves() == []


def test_standby_hold_resets_on_far_wrist_jump() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 0.0
    palm = make_hand("open_palm")
    for _ in range(7):  # 0.7 s of hold toward the 1.0 s threshold
        session.on_frames(frame(palm, t=t))
        t += 0.1
    far = shift(palm, 0.30, 0.0)  # replacement hand, same label
    for _ in range(7):  # 0.7 s more: must NOT arm by label alone
        session.on_frames(frame(far, t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    for _ in range(12):  # continuous hold from the far position arms cleanly
        session.on_frames(frame(far, t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_read_failure_releases_held_button_even_if_teardown_fails() -> None:
    class _ThrowingTracker:
        def close(self) -> None:
            raise RuntimeError("teardown boom")

        def read_bgr(self) -> None:
            raise RuntimeError("read boom")

        def process(self, bgr: object) -> None:
            return None

    sink = RecordingInputSink()
    session = armed_session(sink)
    bridge = CameraBridge(session, 0, tracker_factory=lambda i: _ThrowingTracker())
    bridge.tracker = _ThrowingTracker()
    bridge.camera_ok = True
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))  # press
    bridge.on_read_failure()
    assert sink.count("release") == 1
    assert state_of(session) == SessionState.STANDBY
    assert session.status().camera_open is False
    assert bridge.tracker is None


def test_wheel_accumulator_carries_fractions() -> None:
    acc = WheelAccumulator()
    assert acc.add(0.4, 0.0) == (0, 0)  # below one step: nothing sent
    assert acc.add(0.6, 0.0) == (1, 0)  # fraction carried to a whole step
    assert acc.add(-2.5, 1.2) == (-2, 1)  # truncation toward zero, both axes
    acc.reset()
    assert acc.add(0.4, 0.0) == (0, 0)  # reset drops the carry


def test_scroll_below_wheel_step_sends_nothing() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("scroll"), t=t))  # transition rebase
    t += 0.1
    hand = make_hand("scroll")
    for _ in range(3):  # tiny motion: 0.005*gain*40 = 0.4 wheel units
        hand = shift(hand, 0.005, 0.0)
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert session.status().last_action != "scroll"
    assert session.status().last_suppressed_reason == "scroll below wheel step"
    assert session.status().last_scroll is None
    hand = shift(hand, 0.05, 0.0)  # now a real step
    session.on_frames(frame(hand, t=t))
    assert session.status().last_scroll is not None
    assert session.status().last_scroll != (0, 0)


def test_second_palm_does_not_clear_the_latch() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("fist"), t=t))  # break the arm latch
    t += 0.1
    for _ in range(12):  # palm hold -> "palm hold" disarm, latch set
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    assert session.status().last_suppressed_reason == "palm hold"
    # A second palm appears; standby_hand returns None. The latched hand is
    # still visibly holding, so the latch must survive.
    session.on_frames(frame(make_hand("open_palm"), make_hand("open_palm", "Left"), t=t))
    t += 0.1
    for _ in range(12):  # original palm, continuously held: must NOT re-arm
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    session.on_frames(frame(make_hand("fist"), t=t))  # observed pose break
    t += 0.1
    for _ in range(12):
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def test_loss_disarm_does_not_latch_a_fresh_palm() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    for _ in range(6):  # 0.6 s of loss: past the 0.4 s timeout
        session.on_frames(frame(t=t))
        t += 0.1
    assert state_of(session) == SessionState.STANDBY
    assert session.status().last_suppressed_reason == "tracking lost"
    for _ in range(12):  # a fresh palm must be able to arm without a pose break
        session.on_frames(frame(make_hand("open_palm"), t=t))
        t += 0.1
    assert state_of(session) == SessionState.ARMED


def _band_hand() -> Hand:
    """Pinch-classified gap of ~0.33: inside the hysteresis band."""
    palm = make_hand("pinch")
    lms = list(palm.landmarks)
    scale = ((lms[0][0] - lms[9][0]) ** 2 + (lms[0][1] - lms[9][1]) ** 2) ** 0.5
    target = 0.33 * scale
    tx, ty = lms[4][0], lms[4][1]
    lms[8] = (tx, ty + target, 0.0)  # index tip straight below the thumb tip
    return Hand(landmarks=tuple(lms), handedness="Right")


def test_pinch_hysteresis_band_holds_then_releases() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))  # press (gap 0.046)
    assert sink.count("press") == 1
    t += 0.1
    session.on_frames(frame(_band_hand(), t=t))  # gap ~0.33: jitter band
    assert sink.count("release") == 0, "band must not release the drag"
    t += 0.1
    session.on_frames(frame(make_hand("fist"), t=t))  # gap 0.462: past release
    assert sink.count("release") == 1
    t += 0.1
    session.on_frames(frame(_band_hand(), t=t))  # band again: no re-press
    assert sink.count("press") == 1


def test_reacquired_open_palm_clears_pinch_entry_block() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(t=t))  # gap
    t += 0.1
    session.on_frames(frame(make_hand("open_palm"), t=t))  # verified non-pinch
    t += 0.1
    session.on_frames(frame(make_hand("pinch"), t=t))  # genuine fresh pinch
    assert sink.count("press") == 1
    assert session.status().last_suppressed_reason is None


def test_healthy_resume_emits_no_reopen_event() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    bridge = CameraBridge(session, 0, tracker_factory=_factory(False))
    bridge.open()
    session.pause()  # paused without closing the tracker
    bridge.on_resume()
    kinds = [e.kind for e in session.status().recent_events]
    assert "resumed" in kinds
    assert "camera_reopened" not in kinds
