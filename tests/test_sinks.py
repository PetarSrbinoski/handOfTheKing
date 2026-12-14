"""Exercise Windows delivery without creating a real mouse controller."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterator
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import frame, make_hand, shift

from gesture_control.sinks import WindowsInputSink

from test_arming import armed_session


@pytest.fixture
def mouse(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mouse = Mock()
    button = SimpleNamespace(left=object(), right=object())
    monkeypatch.setitem(sys.modules, "pynput.mouse", SimpleNamespace(Button=button, Controller=lambda: mouse))
    keyboard = Mock()
    monkeypatch.setitem(
        sys.modules,
        "pynput.keyboard",
        SimpleNamespace(Key=SimpleNamespace(ctrl=object()), Controller=lambda: keyboard),
    )
    keybd = Mock()
    user32 = SimpleNamespace(GetSystemMetrics=lambda i: (1000, 500)[i], keybd_event=keybd)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    mouse.keybd = keybd
    return mouse


@pytest.fixture
def sink(mouse: Mock) -> Iterator[WindowsInputSink]:
    sink = WindowsInputSink()
    try:
        yield sink
    finally:
        sink.close()


def test_windows_sink_sends_whole_pixels_and_wheel_steps(sink: WindowsInputSink, mouse: Mock) -> None:
    sink.move(-0.0005, 0.001)
    mouse.move.assert_not_called()
    sink.move(-0.0005, 0.001)
    mouse.move.assert_called_once_with(-1, 1)

    assert sink.scroll(-0.0625, 0.0625) == (0, 0)
    mouse.scroll.assert_not_called()
    assert sink.scroll(-0.0625, 0.0625) == (0.125, 0.125)
    mouse.scroll.assert_called_once_with(0.125, 0.125)
    assert sink.scroll(0.125, 0.0) == (-0.125, 0)
    mouse.scroll.assert_called_with(0, -0.125)


def test_windows_sink_shortcut_presses_then_releases_keys(sink: WindowsInputSink, mouse: Mock) -> None:
    sink.shortcut("win", "ctrl", "left")
    calls = mouse.keybd.call_args_list
    assert [c.args[0] for c in calls if c.args[2] == 0] == [0x5B, 0xA2, 0x25]  # KEYEVENTF_KEYUP = 2
    assert [c.args[0] for c in calls if c.args[2] == 2] == [0x25, 0xA2, 0x5B]
    sink.shortcut("win", "d")  # letters fall back to their ASCII code
    assert [c.args[0] for c in mouse.keybd.call_args_list[-4:] if c.args[2] == 0] == [0x5B, 0x44]


def test_cursor_delivers_one_camera_delta_in_smaller_updates(sink: WindowsInputSink, mouse: Mock) -> None:
    finished = Event()
    total = 0

    def receive(x: int, y: int) -> None:
        nonlocal total
        total += x
        if total == 23:
            finished.set()

    mouse.move.side_effect = receive
    assert sink.move(0.023, 0)
    assert finished.wait(1)
    writes = [x for ((x, _), _) in mouse.move.call_args_list]
    assert len(writes) >= 2 and 0 < writes[0] <= 6  # overdue worker slices may coalesce
    assert sum(writes) == 23


def test_subpixel_update_is_not_reported_as_a_sent_movement(sink: WindowsInputSink, mouse: Mock) -> None:
    session = armed_session(sink)
    point = make_hand("point")
    session.on_frames(frame(point, t=1.5))
    assert session.on_frames(frame(shift(point, 0.01025, 0), t=1.54)) == []
    mouse.move.assert_not_called()
    events = session.on_frames(frame(shift(point, 0.02, 0), t=1.58))
    assert [e.action for e in events if e.kind == "action_sent"] == ["move pointer"]
    assert mouse.move.called


def test_losing_tracking_cancels_buffered_drag_and_releases_button(sink: WindowsInputSink, mouse: Mock) -> None:
    late_move = Event()

    def receive(x: int, y: int) -> None:
        if mouse.release.called:
            late_move.set()

    mouse.move.side_effect = receive
    session = armed_session(sink)
    pinch = make_hand("pinch")
    session.on_frames(frame(pinch, t=1.5))
    session.on_frames(frame(shift(pinch, 0.04, 0), t=1.54))
    assert mouse.move.called
    session.on_frames(frame(t=1.58))
    mouse.release.assert_called_once()
    assert not late_move.wait(0.06)


def test_pinch_press_cancels_buffered_pointing(sink: WindowsInputSink, mouse: Mock) -> None:
    late_move = Event()

    def receive(x: int, y: int) -> None:
        if mouse.press.called:
            late_move.set()

    mouse.move.side_effect = receive
    session = armed_session(sink)
    point = make_hand("point")
    session.on_frames(frame(point, t=1.5))
    session.on_frames(frame(shift(point, 0.04, 0), t=1.54))
    assert mouse.move.called
    session.on_frames(frame(shift(make_hand("pinch"), 0.04, 0), t=1.58))
    mouse.press.assert_called_once()
    try:
        assert not late_move.wait(0.06)
    finally:
        session.shutdown()


def test_worker_failure_is_reported_and_does_not_block_release(sink: WindowsInputSink, mouse: Mock) -> None:
    failed = Event()

    def receive(x: int, y: int) -> None:
        if mouse.move.call_count > 1:
            failed.set()
            raise OSError("fake cursor failure")

    mouse.move.side_effect = receive
    session = armed_session(sink)
    pinch = make_hand("pinch")
    session.on_frames(frame(pinch, t=1.5))
    session.on_frames(frame(shift(pinch, 0.04, 0), t=1.54))
    assert failed.wait(1)
    with pytest.raises(RuntimeError, match="cursor update failed"):
        sink.check_motion()
    session.on_camera_error()
    mouse.release.assert_called_once()
