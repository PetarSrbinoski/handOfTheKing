"""Core vocabulary: hand frames, session states, events, status reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

Landmarks = tuple[tuple[float, float, float], ...]


class SessionState(Enum):
    STANDBY = "standby"
    ARMED = "armed"
    PAUSED = "paused"


@dataclass(frozen=True)
class Hand:
    """One detected hand: 21 normalized landmarks (x, y, z), y growing down."""

    landmarks: Landmarks
    handedness: str | None  # "Left"/"Right" from the tracker; None = uncertain


@dataclass(frozen=True)
class HandFrame:
    hands: tuple[Hand, ...]
    timestamp: float  # seconds, monotonic


@dataclass(frozen=True)
class Event:
    """Something the app should surface (debug view, console log)."""

    kind: str  # armed, disarmed, paused, resumed, camera_*, action_sent, gesture_suppressed, shutdown
    action: str | None = None  # Desktop Action sent, for action_sent
    reason: str | None = None  # why suppressed / disarmed, where applicable


@dataclass
class StatusReport:
    """Snapshot for the debug view and console status (ticket 01)."""

    state: SessionState
    camera_open: bool
    arming_progress: float = 0.0  # 0..1 progress of the current arming hold
    tracking: str = "none"  # ok | lost | uncertain | none
    controlling_hand: str | None = None
    last_pose: str | None = None
    last_gesture: str | None = None
    last_action: str | None = None
    last_suppressed_reason: str | None = None
    last_scroll: tuple[float, float] | None = None  # signed detents (y, x) actually sent
    key_held: bool = False  # a push-to-talk key (Caps Lock) is currently down
    recent_events: list[Event] = field(default_factory=list)
