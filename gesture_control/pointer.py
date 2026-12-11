"""Relative pointer: cursor follows hand motion deltas, never absolute position."""

from __future__ import annotations

import math

from .model import Hand
from .poses import palm_center


class RelativePointer:
    """Track the palm so finger motion alone doesn't move the cursor."""

    def __init__(self, gain: float = 2.0, deadzone: float = 0.005) -> None:
        self.gain = gain
        self.deadzone = deadzone
        self._baseline: tuple[float, float] | None = None
        self._smooth: tuple[float, float] | None = None
        self._prev_raw: tuple[float, float] | None = None

    def rebase(self, hand: Hand | None) -> None:
        center = palm_center(hand.landmarks) if hand else None
        self._baseline = self._smooth = self._prev_raw = center

    def delta(self, hand: Hand) -> tuple[float, float] | None:
        center = palm_center(hand.landmarks)
        if self._baseline is None or self._smooth is None:
            self.rebase(hand)
            return None
        if center == self._prev_raw:
            # Drop the lag without emitting it or changing the deadzone offset.
            self._baseline = (
                center[0] + (self._baseline[0] - self._smooth[0]),
                center[1] + (self._baseline[1] - self._smooth[1]),
            )
            self._smooth = center
            return None
        self._prev_raw = center
        x = (center[0] + self._smooth[0]) * 0.5
        y = (center[1] + self._smooth[1]) * 0.5
        self._smooth = x, y
        dx, dy = x - self._baseline[0], y - self._baseline[1]
        distance = math.hypot(dx, dy)
        if distance <= self.deadzone:
            return None
        # Retain the deadzone offset instead of dumping it as a jump every few frames.
        scale = 1 - self.deadzone / distance
        dx, dy = dx * scale, dy * scale
        self._baseline = self._baseline[0] + dx, self._baseline[1] + dy
        return (-dx * self.gain, dy * self.gain)
