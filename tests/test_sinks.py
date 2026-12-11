"""Exercise Windows delivery without creating a real mouse controller."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gesture_control.sinks import WindowsInputSink


def test_windows_sink_sends_whole_pixels_and_wheel_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    mouse = Mock()
    monkeypatch.setitem(sys.modules, "pynput.mouse", SimpleNamespace(Button=object(), Controller=lambda: mouse))
    user32 = SimpleNamespace(GetSystemMetrics=lambda i: (1000, 500)[i])
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(user32=user32), raising=False)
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
