"""Ticket 05: double-click and right-click, as complete sessions.

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out), per the spec's single test boundary.
"""

from __future__ import annotations

import sys
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import frame, make_hand, shift

from gesture_control.session import ControlSession, SessionConfig
from gesture_control.sinks import RecordingInputSink, WindowsInputSink

from test_arming import armed_session


# -- double-click -------------------------------------------------------------


def test_two_quick_pinches_send_two_press_pairs_and_label_double_click() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))
    t += 0.1
    assert sink.count("press") == 1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    assert sink.count("release") == 1
    session.on_frames(frame(make_hand("pinch"), t=t))  # 0.2 s after the first press
    t += 0.1
    assert sink.count("press") == 2
    assert session.status().last_gesture == "double_click"
    session.on_frames(frame(make_hand("open_palm"), t=t))
    assert sink.count("release") == 2  # delivery unchanged: the OS combines the pair


def test_double_click_window_boundary() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink, SessionConfig(double_click_window_s=0.35))
    session.on_frames(frame(make_hand("pinch"), t=1.5))
    session.on_frames(frame(make_hand("open_palm"), t=1.6))
    session.on_frames(frame(make_hand("pinch"), t=1.84))  # 0.34 s after: inside the window
    assert session.status().last_gesture == "double_click"
    session.on_frames(frame(make_hand("open_palm"), t=1.94))
    session.on_frames(frame(make_hand("pinch"), t=2.3))  # 0.46 s after: single
    assert session.status().last_gesture == "pinch"


def test_pointer_motion_between_presses_disqualifies_double_click() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink, SessionConfig(double_click_window_s=10.0))
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    point = make_hand("point")
    session.on_frames(frame(point, t=t))  # rebase
    t += 0.1
    session.on_frames(frame(shift(point, 0.02, 0.0), t=t))  # delivered pointer motion
    t += 0.1
    assert sink.moves()
    session.on_frames(frame(make_hand("pinch"), t=t))  # within a 10 s window, but dragged
    assert sink.count("press") == 2
    assert session.status().last_gesture == "pinch"


def test_pause_resets_the_double_click_window() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink, SessionConfig(double_click_window_s=10.0))
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    session.pause()
    session.resume()
    session.on_frames(frame(make_hand("point"), t=t))  # breaks the thumb-up latch
    t += 0.1
    for _ in range(15):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    session.on_frames(frame(make_hand("pinch"), t=t))
    assert sink.count("press") == 2
    assert session.status().last_gesture == "pinch"  # window did not survive the pause


def test_tracking_loss_resets_the_double_click_window() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink, SessionConfig(double_click_window_s=10.0))
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    for _ in range(6):  # past the loss timeout: disarmed
        session.on_frames(frame(make_hand("point", handedness="Left"), t=t))
        t += 0.1
    session.on_frames(frame(make_hand("point"), t=t))  # re-shown, breaks the latch
    t += 0.1
    for _ in range(15):
        session.on_frames(frame(make_hand("thumb_up"), t=t))
        t += 0.1
    session.on_frames(frame(make_hand("pinch"), t=t))
    assert sink.count("press") == 2
    assert session.status().last_gesture == "pinch"


# -- right-click ---------------------------------------------------------------


def test_right_click_pose_fires_once_without_a_primary_press() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    for _ in range(5):  # held pose: one command, no repeats
        session.on_frames(frame(make_hand("right_click"), t=t))
        t += 0.1
    assert sink.count("right_click") == 1
    assert sink.count("press") == 0
    assert session.status().last_pose == "right_click"
    assert session.status().last_gesture == "right_click"


def test_pinch_held_into_right_click_releases_before_firing() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))  # primary press
    t += 0.1
    assert sink.count("press") == 1
    session.on_frames(frame(make_hand("right_click"), t=t))  # thumb stays on the middle: gap alone would not release
    t += 0.1
    session.on_frames(frame(make_hand("right_click"), t=t))
    ops = [o for o, _ in sink.ops]
    assert "release" in ops and "right_click" in ops
    assert ops.index("release") < ops.index("right_click")  # no drag carries into the context menu
    assert session.status().last_gesture == "right_click"


def test_right_click_leaving_and_reentering_fires_again() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("right_click"), t=t))
    t += 0.1
    assert sink.count("right_click") == 1
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("right_click"), t=t))
    t += 0.1
    assert sink.count("right_click") == 2  # fresh entry, fresh command


def test_right_click_during_tracking_loss_needs_a_fresh_entry() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("right_click"), t=t))
    t += 0.1
    assert sink.count("right_click") == 1
    session.on_frames(frame(t=t))  # one loss frame, under the timeout
    t += 0.1
    session.on_frames(frame(make_hand("right_click"), t=t))  # reacquired, still held
    t += 0.1
    assert sink.count("right_click") == 1  # no spurious click on reacquire
    session.on_frames(frame(make_hand("open_palm"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("right_click"), t=t))
    assert sink.count("right_click") == 2


def test_right_click_after_a_pinch_releases_the_pinch_first() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("pinch"), t=t))
    t += 0.1
    assert sink.count("press") == 1
    session.on_frames(frame(make_hand("right_click"), t=t))
    t += 0.1
    session.on_frames(frame(make_hand("right_click"), t=t))
    t += 0.1
    assert sink.count("release") == 1
    assert sink.count("right_click") == 1
    order = [o for o, _ in sink.ops]
    assert order.index("release") < order.index("right_click")


# -- Windows delivery ----------------------------------------------------------


def _fake_pynput(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, object, object]:
    mouse = Mock()
    left, right = object(), object()
    monkeypatch.setitem(
        sys.modules, "pynput.mouse",
        SimpleNamespace(Button=SimpleNamespace(left=left, right=right), Controller=lambda: mouse),
    )
    user32 = SimpleNamespace(GetSystemMetrics=lambda i: (1000, 500)[i])
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    return mouse, left, right


def test_windows_right_click_presses_and_releases_the_right_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse, _left, right = _fake_pynput(monkeypatch)
    sink = WindowsInputSink()
    sink.right_click()
    assert mouse.press.call_args[0][0] is right
    assert mouse.release.call_args[0][0] is right
    assert mouse.press.call_count == mouse.release.call_count == 1
    sink.close()
