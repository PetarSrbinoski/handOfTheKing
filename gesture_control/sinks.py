"""Input delivery boundary. Tests inject RecordingInputSink; Windows uses pynput."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class InputSink(Protocol):
    def move(self, dx: float, dy: float) -> bool: ...  # true if movement was sent
    def press(self) -> None: ...
    def release(self) -> None: ...
    # Fractional detents in screen directions; returns sent steps in wheel directions.
    def scroll(self, dy: float, dx: float) -> tuple[int, int]: ...
    def reset_scroll(self, *, vertical: bool = True, horizontal: bool = True) -> None: ...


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
        self.ops: list[tuple[str, tuple[float, ...]]] = []
        self._wheels = StepAccumulator()

    def move(self, dx: float, dy: float) -> bool:
        self.ops.append(("move", (dx, dy)))
        return True

    def press(self) -> None:
        self.ops.append(("press", ()))

    def release(self) -> None:
        self.ops.append(("release", ()))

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


class WindowsInputSink:
    """Real mouse control on Windows; pynput imported lazily so the rest of
    the package (and the test suite) runs without it."""

    def __init__(self) -> None:
        import ctypes

        from pynput.mouse import Button, Controller

        self._button = Button
        self._mouse = Controller()
        self._wheels = StepAccumulator()
        self._pixels = StepAccumulator()
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        self._width = user32.GetSystemMetrics(0)
        self._height = user32.GetSystemMetrics(1)

    def move(self, dx: float, dy: float) -> bool:
        x, y = self._pixels.add(dx * self._width, dy * self._height)
        if not (x or y):
            return False
        self._mouse.move(x, y)
        return True

    def press(self) -> None:
        self._mouse.press(self._button.left)

    def release(self) -> None:
        self._mouse.release(self._button.left)

    def scroll(self, dy: float, dx: float) -> tuple[int, int]:
        # pynput positive y scrolls up; session dy is "scroll down" positive.
        # Fractional motion carries over until it makes whole wheel steps.
        steps = self._wheels.add(-dy, dx)
        if steps != (0, 0):
            self._mouse.scroll(steps[1], steps[0])  # (horizontal, vertical)
        return steps

    def reset_scroll(self, *, vertical: bool = True, horizontal: bool = True) -> None:
        self._wheels.reset(vertical, horizontal)
