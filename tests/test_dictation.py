"""Ticket 11: middle+ring+pinky toggle pose drives Wispr Flow via Caps Lock.

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out), per the spec's single test boundary. Flow itself
is out of scope: the session must send exactly one key-down per toggle entry
that starts dictation and one key-up per entry that ends it.
"""

from __future__ import annotations

from conftest import frame, make_hand

from gesture_control.poses import classify
from gesture_control.session import ControlSession
from gesture_control.sinks import RecordingInputSink
from test_arming import armed_session, state_of


def feed(session: ControlSession, pose: str, seconds: float, t: float) -> float:
    """Feed one pose for `seconds` at 10 FPS; return the next timestamp."""
    step = 0.1
    for _ in range(int(round(seconds / step))):
        session.on_frames(frame(make_hand(pose), t=t))
        t += step
    return t


def count(sink: RecordingInputSink, op: str) -> int:
    return sum(1 for o, _ in sink.ops if o == op)


def test_dictation_pose_classifies_as_dictate_not_pinky() -> None:
    assert classify(make_hand("dictate").landmarks) == "dictate"
    assert classify(make_hand("pinky").landmarks) == "pinky"  # the recentre pose survives


def test_toggle_starts_then_a_second_entry_stops_dictation() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "dictate", 0.8, 0.0)  # entry hold starts dictation
    assert count(sink, "key_down") == 1
    assert session.status().key_held is True
    t = feed(session, "point", 0.4, t)  # changing pose does NOT stop it
    assert count(sink, "key_up") == 0
    assert session.status().key_held is True
    t = feed(session, "dictate", 0.8, t)  # second entry stops and inserts
    assert count(sink, "key_up") == 1
    assert count(sink, "key_down") == 1  # the stop is a key-up, not another key-down
    assert session.status().key_held is False
    t = feed(session, "point", 0.2, t)  # pose must leave before the next toggle
    t = feed(session, "dictate", 0.8, t)  # third entry starts again
    assert count(sink, "key_down") == 2


def test_held_pose_does_not_repeat() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    feed(session, "dictate", 2.0, 0.0)
    assert count(sink, "key_down") == 1
    assert count(sink, "key_up") == 0


def test_brief_pose_wobble_during_entry_still_starts_dictation() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "dictate", 0.3, 0.0)  # hold anchor set, not fired yet
    session.on_frames(frame(make_hand("fist"), t=t))  # one 0.1 s flicker
    t += 0.1
    t = feed(session, "dictate", 0.3, t)  # back inside the wobble window
    assert count(sink, "key_down") == 1  # the flicker did not reset the entry hold
    assert count(sink, "key_up") == 0


def test_interruption_releases_key_and_requires_a_fresh_entry() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    hand = make_hand("dictate")
    t = 0.0
    for _ in range(8):  # 0.8 s of dictation
        session.on_frames(frame(hand, t=t))
        t += 0.1
    assert count(sink, "key_down") == 1
    session.on_frames(frame(t=t))  # tracking loss with the pose still held
    t += 0.1
    assert count(sink, "key_up") == 1
    assert session.status().key_held is False
    # Reacquired still in the pose: blocked until the pose leaves and returns.
    t = feed(session, "dictate", 0.8, t)
    assert count(sink, "key_down") == 1  # no delayed key-down
    t = feed(session, "point", 0.3, t)
    t = feed(session, "dictate", 0.8, t)
    assert count(sink, "key_down") == 2  # a fresh entry dictates again


def test_pause_shutdown_camera_error_and_disarm_all_release_the_key() -> None:
    for interrupt in ("pause", "shutdown", "camera", "disarm"):
        sink = RecordingInputSink()
        session = armed_session(sink)
        t = feed(session, "dictate", 0.6, 0.0)
        assert count(sink, "key_down") == 1, interrupt
        if interrupt == "pause":
            session.pause()
        elif interrupt == "shutdown":
            session.shutdown()
        elif interrupt == "camera":
            session.on_camera_error()
        else:
            t = feed(session, "thumb_up", 1.2, t)  # sustained hold disarms
        assert count(sink, "key_up") == 1, interrupt
        assert session.status().key_held is False, interrupt


def test_other_poses_are_inert_between_the_toggles() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "dictate", 0.8, 0.0)  # dictation started
    assert count(sink, "key_down") == 1
    mark = len(sink.ops)
    t = feed(session, "pinch", 0.6, t)  # no press
    t = feed(session, "point", 0.6, t)  # no pointer motion
    t = feed(session, "scroll", 0.4, t)  # no scroll
    assert sink.ops[mark:] == []  # every in-between pose is suppressed
    assert session.status().last_suppressed_reason == "dictation active"
    t = feed(session, "dictate", 0.8, t)  # the toggle still stops afterwards
    assert count(sink, "key_up") == 1


def test_disarm_still_releases_the_key_during_dictation() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = feed(session, "dictate", 0.6, 0.0)
    assert count(sink, "key_down") == 1
    t = feed(session, "thumb_up", 1.2, t)  # the lockout must not block disarm
    assert count(sink, "key_up") == 1
    assert session.status().key_held is False


def test_dictation_pose_does_not_press_keys_while_standby() -> None:
    sink = RecordingInputSink()
    session = ControlSession(sink)
    feed(session, "dictate", 1.0, 0.0)
    assert count(sink, "key_down") == 0
    assert state_of(session) is not None  # sanity: session untouched
