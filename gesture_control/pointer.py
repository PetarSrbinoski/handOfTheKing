"""Relative pointer: cursor follows hand motion deltas, never absolute position."""

from __future__ import annotations

from .model import Hand


class RelativePointer:
    """Accumulates index-tip motion as relative screen movement.

    Rebases to the current tip after each delivered delta, so a stationary
    hand produces no movement. `rebase()` after any freeze (fist, scroll,
    pause, tracking loss) prevents a jump when motion resumes.
    """

    def __init__(self, gain: float = 2.0, deadzone: float = 0.005, mirror_x: bool = True) -> None:
        self.gain = gain
        self.deadzone = deadzone
        self.mirror_x = mirror_x
        self._baseline: tuple[float, float] | None = None

    def rebase(self, hand: Hand | None) -> None:
        self._baseline = (hand.landmarks[8][0], hand.landmarks[8][1]) if hand else None

    def delta(self, hand: Hand) -> tuple[float, float] | None:
        """Movement since the last call, or None below deadzone/noise."""
        tip = (hand.landmarks[8][0], hand.landmarks[8][1])
        if self._baseline is None:
            self._baseline = tip
            return None
        dx = tip[0] - self._baseline[0]
        dy = tip[1] - self._baseline[1]
        if self.mirror_x:
            dx = -dx
        if max(abs(dx), abs(dy)) < self.deadzone:
            return None  # baseline holds: slow motion accumulates, never drops
        self._baseline = tip
        return (dx * self.gain, dy * self.gain)
