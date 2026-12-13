"""Tickets 05+06: double-click, right-click, and zoom, as complete sessions.

Seam: ControlSession.on_frames (synthetic frames in) and the InputSink the
session drives (effects out), per the spec's single test boundary.
"""

from __future__ import annotations

import math
import sys
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import frame, hand_scale, make_hand, shift

from gesture_control.model import Hand
from gesture_control.session import ControlSession, SessionConfig
from gesture_control.sinks import RecordingInputSink, WindowsInputSink

from test_arming import armed_session

THUMB_TIP = 4  # landmark index; the zoom tests move only this tip


def _spread_unit() -> tuple[float, float]:
    """Unit vector from the index tip through the thumb tip: outward spread."""
    hand = make_hand("zoom")
    tx, ty = hand.landmarks[THUMB_TIP][:2]
    sx, sy = hand.landmarks[8][:2]  # vector start: the index tip
    d = math.hypot(tx - sx, ty - sy)
    return ((tx - sx) / d, (ty - sy) / d)


def _zoom_hand(offset: float) -> Hand:
    """Zoom hand with the thumb tip pushed outward by offset (normalized units)."""
    hand = make_hand("zoom")
    pts = list(hand.landmarks)
    ux, uy = _spread_unit()
    x, y, z = pts[THUMB_TIP]
    pts[THUMB_TIP] = (x + ux * offset, y + uy * offset, z)
    return Hand(landmarks=tuple(pts), handedness="Right")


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
    session.on_frames(frame(make_hand("point"), t=t))  # breaks the palm latch
    t += 0.1
    for _ in range(15):
        session.on_frames(frame(make_hand("open_palm"), t=t))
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
        session.on_frames(frame(make_hand("open_palm"), t=t))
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


# -- zoom ----------------------------------------------------------------------


def test_zoom_entry_is_recognized_and_below_step_is_silent() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("zoom"), t=t))
    t += 0.1
    assert session.status().last_pose == "zoom"
    scale = hand_scale(make_hand("zoom"))
    ux, uy = _spread_unit()
    session.on_frames(frame(_zoom_hand(0.1 * scale), t=t))  # small wiggle
    t += 0.1
    assert sink.count("zoom") == 0
    assert sink.moves() == []
    assert session.status().last_suppressed_reason == "zoom below step"


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_zoom_in_notch_count_is_fps_independent(fps: int) -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    session.on_frames(frame(make_hand("zoom"), t=t))  # entry sets the baseline
    t += 1.0 / fps
    total = 0.615 * hand_scale(make_hand("zoom"))  # one continuous spread over ~1 s
    ux, uy = _spread_unit()
    for i in range(fps):
        session.on_frames(frame(_zoom_hand(total * (i + 1) / fps), t=t))
        t += 1.0 / fps
    zooms = [a[0] for o, a in sink.ops if o == "zoom"]
    assert zooms, "spread past the step must notch"
    assert set(zooms) == {1}  # every notch is "in"
    assert len(zooms) == 2  # 0.615 of spread at 0.15 per notch, whatever the fps

def test_zoom_out_notches_with_direction_minus_one() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    scale = hand_scale(make_hand("zoom"))
    ux, uy = _spread_unit()
    session.on_frames(frame(_zoom_hand(0.3 * scale), t=t))  # wide entry
    t += 0.1
    total = 0.5 * scale  # pull back in, through the release band's upper range
    for i in range(10):
        session.on_frames(frame(_zoom_hand(0.3 * scale - total * (i + 1) / 10), t=t))
        t += 0.1
    zooms = [a[0] for o, a in sink.ops if o == "zoom"]
    assert zooms and set(zooms) == {-1}


def test_zoom_reversal_discards_partial_progress() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    scale = hand_scale(make_hand("zoom"))
    session.on_frames(frame(make_hand("zoom"), t=t))  # baseline
    t += 0.1
    session.on_frames(frame(_zoom_hand(0.3 * scale), t=t))  # past one step in
    t += 0.1
    assert sink.count("zoom") == 1
    session.on_frames(frame(_zoom_hand(0.1 * scale), t=t))  # back below the notched anchor
    t += 0.1
    assert sink.count("zoom") == 1  # reversal re-anchors, no notch
    assert session.status().last_suppressed_reason == "zoom direction changed"


def test_zoom_held_pose_never_moves_the_pointer_or_scrolls() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    hand = make_hand("zoom")
    for _ in range(4):  # translated, spread unchanged: silent, frozen pointer
        session.on_frames(frame(shift(hand, 0.02, 0.0), t=t))
        t += 0.1
    assert sink.moves() == []
    assert sink.count("zoom") == 0
    assert sink.count("scroll") == 0
    assert sink.count("press") == 0


def test_leaving_zoom_pose_never_notches_on_neutral_spread() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    scale = hand_scale(make_hand("zoom"))
    session.on_frames(frame(make_hand("zoom"), t=t))  # entry sets the baseline
    t += 0.1
    session.on_frames(frame(_zoom_hand(0.3 * scale), t=t))  # past one step: notch
    t += 0.1
    assert sink.count("zoom") == 1
    for _ in range(3):  # hand relaxes to a neutral pointing pose
        session.on_frames(frame(make_hand("point"), t=t))
        t += 0.1
    assert sink.count("zoom") == 1  # neutral spread must not notch


def test_open_thumb_scroll_is_not_zoom() -> None:
    sink = RecordingInputSink()
    session = armed_session(sink)
    t = 1.5
    for _ in range(4):
        session.on_frames(frame(make_hand("scroll_open_thumb"), t=t))
        t += 0.1
    assert session.status().last_pose == "scroll"
    assert sink.count("zoom") == 0
    assert sink.count("move") == 0


# -- Windows delivery ----------------------------------------------------------


def _fake_pynput(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, object, object, object]:
    mouse, kb = Mock(), Mock()
    left, right = object(), object()
    ctrl = object()
    monkeypatch.setitem(
        sys.modules, "pynput.mouse",
        SimpleNamespace(Button=SimpleNamespace(left=left, right=right), Controller=lambda: mouse),
    )
    monkeypatch.setitem(
        sys.modules, "pynput.keyboard",
        SimpleNamespace(Controller=lambda: kb, Key=SimpleNamespace(ctrl=ctrl)),
    )
    user32 = SimpleNamespace(GetSystemMetrics=lambda i: (1000, 500)[i])
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    return mouse, kb, left, right, ctrl


def test_windows_right_click_presses_and_releases_the_right_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse, _kb, _left, right, _ctrl = _fake_pynput(monkeypatch)
    sink = WindowsInputSink()
    sink.right_click()
    assert mouse.press.call_args[0][0] is right
    assert mouse.release.call_args[0][0] is right
    assert mouse.press.call_count == mouse.release.call_count == 1
    sink.close()


def test_windows_zoom_sends_a_ctrl_wheel_notch_and_releases_ctrl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mouse, kb, _left, _right, ctrl = _fake_pynput(monkeypatch)
    sink = WindowsInputSink()
    sink.zoom(1)
    kb.press.assert_called_once_with(ctrl)
    mouse.scroll.assert_called_once_with(0, 1)  # (horizontal, vertical): +vertical = in
    kb.release.assert_called_once_with(ctrl)
    mouse.scroll.side_effect = OSError("boom")
    with pytest.raises(OSError):
        sink.zoom(-1)
    assert kb.release.call_count == 2  # the failed notch still releases Ctrl
    sink.close()
