"""Input delivery boundary. Tests inject RecordingInputSink; Windows uses pynput."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class InputSink(Protocol):
    def move(self, dx: float, dy: float) -> None: ...
    def press(self) -> None: ...
    def release(self) -> None: ...
    def scroll(self, dy: float, dx: float) -> tuple[int, int]: ...
    def reset_scroll(self) -> None: ...


class WheelAccumulator:
    """Carries fractional wheel motion per axis until it makes whole steps."""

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

    def reset(self) -> None:
        self._frac = [0.0, 0.0]


class RecordingInputSink:
    """Records every delivered input as (op, args) tuples, in order."""

    WHEEL_UNITS = 40  # same conversion as WindowsInputSink, minus the accumulator

    def __init__(self) -> None:
        self.ops: list[tuple[str, tuple[float, ...]]] = []

    def move(self, dx: float, dy: float) -> None:
        self.ops.append(("move", (dx, dy)))

    def press(self) -> None:
        self.ops.append(("press", ()))

    def release(self) -> None:
        self.ops.append(("release", ()))

    def scroll(self, dy: float, dx: float) -> tuple[int, int]:
        self.ops.append(("scroll", (dy, dx)))
        return (int(-dy * self.WHEEL_UNITS), int(dx * self.WHEEL_UNITS))

    def reset_scroll(self) -> None:
        self.ops.append(("reset_scroll", ()))

    # -- query helpers used by tests -------------------------------------
    def count(self, op: str) -> int:
        return sum(1 for o, _ in self.ops if o == op)

    def moves(self) -> list[tuple[float, float]]:
        return [(a[0], a[1]) for o, a in self.ops if o == "move"]


class WindowsInputSink:
    """Real mouse control on Windows; pynput imported lazily so the rest of
    the package (and the test suite) runs without it."""

    # Normalized scroll delta -> wheel units. Initial trial; tune at desk.
    WHEEL_UNITS = 40

    def __init__(self) -> None:
        import ctypes

        from pynput.mouse import Button, Controller

        self._button = Button
        self._mouse = Controller()
        self._wheels = WheelAccumulator()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._width = user32.GetSystemMetrics(0)
        self._height = user32.GetSystemMetrics(1)

    def move(self, dx: float, dy: float) -> None:
        self._mouse.move(int(dx * self._width), int(dy * self._height))

    def press(self) -> None:
        self._mouse.press(self._button.left)

    def release(self) -> None:
        self._mouse.release(self._button.left)

    def scroll(self, dy: float, dx: float) -> tuple[int, int]:
        # pynput positive y scrolls up; session dy is "scroll down" positive.
        # Fractional motion carries over until it makes whole wheel steps.
        steps = self._wheels.add(-dy * self.WHEEL_UNITS, dx * self.WHEEL_UNITS)
        if steps != (0, 0):
            self._mouse.scroll(steps[1], steps[0])  # (horizontal, vertical)
        return steps

    def reset_scroll(self) -> None:
        # Interruption (disarm, pause, pose exit): drop any carried fraction.
        self._wheels.reset()
