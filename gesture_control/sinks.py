"""Input delivery boundary. Tests inject RecordingInputSink; Windows uses pynput."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, cast, runtime_checkable

from .cursor import CursorMotion


@runtime_checkable
class InputSink(Protocol):
    def move(self, dx: float, dy: float) -> bool: ...  # true if movement was sent
    def stop_motion(self) -> None: ...  # cancel any buffered pixel motion
    def press(self) -> None: ...
    def release(self) -> None: ...
    def right_click(self) -> None: ...  # context-menu click, no pointer motion
    # Fractional detents in screen directions; returns sent steps in wheel directions.
    def scroll(self, dy: float, dx: float) -> tuple[float, float]: ...
    def reset_scroll(self, *, vertical: bool = True, horizontal: bool = True) -> None: ...
    def center(self) -> None: ...  # warp the cursor to the screen center
    def shortcut(self, *keys: str) -> None: ...  # one key combo, e.g. win+tab
    def key_down(self, key: str) -> None: ...  # press and HOLD a key (push-to-talk)
    def key_up(self, key: str) -> None: ...  # release a held key


class StepAccumulator:
    """Carries fractional motion per axis until it makes whole steps."""

    def __init__(self) -> None:
        self._frac = [0.0, 0.0]  # (y, x)

    def add(self, y: float, x: float) -> tuple[int, int]:
        steps: list[int] = []
        for i, v in enumerate((y, x)):
            total = self._frac[i] + v
            step = int(total)
            self._frac[i] = total - step
            steps.append(step)
        return (steps[0], steps[1])

    def reset(self, first: bool = True, second: bool = True) -> None:
        if first:
            self._frac[0] = 0.0
        if second:
            self._frac[1] = 0.0


class RecordingInputSink:
    """Records every delivered input as (op, args) tuples, in order."""

    def __init__(self) -> None:
        self.ops: list[tuple[str, tuple[Any, ...]]] = []
        self._wheels = StepAccumulator()

    def move(self, dx: float, dy: float) -> bool:
        self.ops.append(("move", (dx, dy)))
        return True

    def stop_motion(self) -> None:
        pass  # this sink has no delayed motion

    def center(self) -> None:
        self.ops.append(("center", ()))

    def press(self) -> None:
        self.ops.append(("press", ()))

    def release(self) -> None:
        self.ops.append(("release", ()))

    def right_click(self) -> None:
        self.ops.append(("right_click", ()))

    def shortcut(self, *keys: str) -> None:
        self.ops.append(("shortcut", keys))

    def key_down(self, key: str) -> None:
        self.ops.append(("key_down", (key,)))

    def key_up(self, key: str) -> None:
        self.ops.append(("key_up", (key,)))

    def scroll(self, dy: float, dx: float) -> tuple[int, int]:
        steps = self._wheels.add(-dy, dx)
        if steps != (0, 0):
            self.ops.append(("scroll", steps))
        return steps

    def reset_scroll(self, *, vertical: bool = True, horizontal: bool = True) -> None:
        self._wheels.reset(vertical, horizontal)

    # -- query helpers used by tests -------------------------------------
    def count(self, op: str) -> int:
        return sum(1 for o, _ in self.ops if o == op)

    def moves(self) -> list[tuple[float, float]]:
        return [(a[0], a[1]) for o, a in self.ops if o == "move"]


# Virtual-key codes for key combos; single letters fall back to their ASCII code.
_VK = {"win": 0x5B, "ctrl": 0xA2, "tab": 0x09, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
       "alt": 0x12, "space": 0x20, "caps": 0x14}


class WindowsInputSink:
    """Real mouse control on Windows; pynput imported lazily so the rest of
    the package (and the test suite) runs without it."""

    def __init__(self) -> None:
        import ctypes

        from pynput.mouse import Button, Controller

        self._button = Button
        self._mouse = Controller()
        self._cursor = CursorMotion(self._mouse.move)
        self._wheels = StepAccumulator()
        self._pixels = StepAccumulator()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._user32 = user32
        self._width = user32.GetSystemMetrics(0)
        self._height = user32.GetSystemMetrics(1)

    def move(self, dx: float, dy: float) -> bool:
        x, y = self._pixels.add(dx * self._width, dy * self._height)
        return bool(x or y) and self._cursor.move(x, y)

    def stop_motion(self) -> None:
        self._cursor.cancel()
        self._pixels.reset()

    def center(self) -> None:
        self.stop_motion()  # buffered slices must not fight the warp
        self._mouse.position = (self._width // 2, self._height // 2)

    def check_motion(self) -> None:
        self._cursor.check()

    def close(self) -> None:
        self._cursor.close()

    def press(self) -> None:
        self.stop_motion()
        self._mouse.press(self._button.left)

    def release(self) -> None:
        self.stop_motion()
        self._mouse.release(self._button.left)

    def right_click(self) -> None:
        self.stop_motion()
        self._mouse.press(self._button.right)
        self._mouse.release(self._button.right)

    def shortcut(self, *keys: str) -> None:
        self.stop_motion()
        codes = [_VK[key] if key in _VK else ord(key.upper()) for key in keys]
        for code in codes:
            self._user32.keybd_event(code, 0, 0, 0)
        for code in reversed(codes):
            self._user32.keybd_event(code, 0, 2, 0)  # KEYEVENTF_KEYUP

    def key_down(self, key: str) -> None:
        code = _VK[key] if key in _VK else ord(key.upper())
        self._user32.keybd_event(code, 0, 0, 0)

    def key_up(self, key: str) -> None:
        code = _VK[key] if key in _VK else ord(key.upper())
        self._user32.keybd_event(code, 0, 2, 0)  # KEYEVENTF_KEYUP

    def scroll(self, dy: float, dx: float) -> tuple[float, float]:
        # Windows pynput multiplies by 120; eighth-detents are exactly 15 native units.
        y, x = self._wheels.add(-dy * 8, dx * 8)
        steps = (y / 8, x / 8)
        if y or x:
            scroll = cast(Callable[[float, float], None], self._mouse.scroll)
            scroll(steps[1], steps[0])  # (horizontal, vertical)
        return steps

    def reset_scroll(self, *, vertical: bool = True, horizontal: bool = True) -> None:
        self._wheels.reset(vertical, horizontal)
