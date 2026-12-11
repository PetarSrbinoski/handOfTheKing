"""Exercise Windows delivery without creating a real mouse controller."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import frame, make_hand, shift

from gesture_control.sinks import WindowsInputSink

from test_arming import armed_session


@pytest.fixture
def mouse(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mouse = Mock()
    monkeypatch.setitem(sys.modules, "pynput.mouse", SimpleNamespace(Button=object(), Controller=lambda: mouse))
    user32 = SimpleNamespace(GetSystemMetrics=lambda i: (1000, 500)[i])
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
    return mouse


def test_windows_sink_sends_whole_pixels_and_wheel_steps(mouse: Mock) -> None:
    sink = WindowsInputSink()
    sink.move(-0.0005, 0.001)
    mouse.move.assert_not_called()
    sink.move(-0.0005, 0.001)
    mouse.move.assert_called_once_with(-1, 1)

    assert sink.scroll(-0.5, 0.5) == (0, 0)
    mouse.scroll.assert_not_called()
    assert sink.scroll(-0.5, 0.5) == (1, 1)
    mouse.scroll.assert_called_once_with(1, 1)
    assert sink.scroll(1.0, 0.0) == (-1, 0)
    mouse.scroll.assert_called_with(0, -1)


def test_subpixel_update_is_not_reported_as_a_sent_movement(mouse: Mock) -> None:
    session = armed_session(WindowsInputSink())
    point = make_hand("point")
    session.on_frames(frame(point, t=1.5))
    assert session.on_frames(frame(shift(point, 0.01025, 0), t=1.54)) == []
    mouse.move.assert_not_called()
    events = session.on_frames(frame(shift(point, 0.02, 0), t=1.58))
    assert [e.action for e in events if e.kind == "action_sent"] == ["move pointer"]
    mouse.move.assert_called_once()
