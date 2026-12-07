"""ControlSession: the complete control session — the spec's test boundary.

Drive it with synthetic HandFrames; observe state, camera availability, and
effects delivered to the InputSink. One session owns arming, Controlling Hand
ownership, safe release, and status reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import poses
from .pointer import RelativePointer
from .sinks import InputSink
from .model import Event, Hand, HandFrame, SessionState, StatusReport


@dataclass
class SessionConfig:
    arming_hold_s: float = 1.0  # initial trial; tune at desk
    loss_timeout_s: float = 0.4
    pointer_gain: float = 2.0
    pointer_deadzone: float = 0.005


class ControlSession:
    def __init__(self, sink: InputSink, config: SessionConfig | None = None) -> None:
        self._sink = sink
        self._cfg = config or SessionConfig()
        self._state = SessionState.STANDBY
        self._camera_open = True
        self._closed = False
        self._controlling: str | None = None
        self._palm_since: float | None = None
        self._palm_latched = False  # pose must be broken before another toggle
        self._palm_hand: str | None = None
        self._prev_pose: str | None = None
        self._pinch_held = False
        self._pinch_entry_blocked = False  # set after a gap: no press without fresh entry
        self._lost_since: float | None = None
        self._tracking = "none"
        self._pointer = RelativePointer(gain=self._cfg.pointer_gain, deadzone=self._cfg.pointer_deadzone)
        self._last_pose: str | None = None
        self._last_gesture: str | None = None
        self._last_action: str | None = None
        self._last_suppressed: str | None = None
        self._recent: list[Event] = []

    # -- manual controls ----------------------------------------------------
    @property
    def state(self) -> SessionState:
        return self._state

    def pause(self) -> list[Event]:
        if self._state is SessionState.PAUSED or self._closed:
            return []
        self._release_held()
        self._camera_open = False
        self._state = SessionState.PAUSED
        self._palm_since = None
        self._palm_hand = None
        self._palm_latched = False  # the pose was broken by the pause itself
        self._controlling = None
        self._lost_since = None  # a pause must not carry a stale loss deadline
        return self._emit(Event(kind="paused"), Event(kind="camera_closed"))

    def resume(self) -> list[Event]:
        if self._state is not SessionState.PAUSED or self._closed:
            return []
        self._camera_open = True
        self._state = SessionState.STANDBY
        return self._emit(Event(kind="resumed"), Event(kind="camera_reopened"))

    def on_camera_error(self) -> list[Event]:
        if self._closed:
            return []
        self._release_held()
        self._camera_open = False
        self._disarm(reason="camera error")
        return self._emit(Event(kind="camera_error"))

    def on_camera_recovered(self) -> list[Event]:
        self._camera_open = True
        return self._emit(Event(kind="camera_reopened"))

    def shutdown(self) -> list[Event]:
        if self._closed:
            return []
        self._release_held()
        self._closed = True
        self._state = SessionState.STANDBY
        self._controlling = None
        return self._emit(Event(kind="shutdown"))

    # -- frame processing ---------------------------------------------------
    def on_frames(self, f: HandFrame) -> list[Event]:
        if self._closed or self._state is SessionState.PAUSED or not self._camera_open:
            return []
        prev_pose = self._last_pose
        hand = poses.hand_of(f.hands, self._controlling)
        self._last_pose = poses.classify(hand.landmarks) if hand else None
        self._prev_pose = prev_pose
        if self._state is SessionState.ARMED:
            if hand is not None and hand.handedness == self._controlling:
                self._tracking = "ok"
            elif any(h.handedness is None for h in f.hands):
                self._tracking = "uncertain"
            else:
                self._tracking = "lost"
        else:
            self._tracking = "ok" if f.hands else "none"

        if self._state is SessionState.STANDBY:
            return self._standby_frames(f, hand)
        return self._armed_frames(f, hand)

    def _standby_frames(self, f: HandFrame, hand: Hand | None) -> list[Event]:
        # Ordinary motion and brief waves are ignored; only a sustained
        # open-palm hold with known handedness can arm.
        if hand is None or hand.handedness is None or self._last_pose != "open_palm":
            if hand is not None and self._last_pose in ("point", "pinch", "scroll", "fist"):
                self._last_suppressed = "not armed"
            self._palm_since = None
            self._palm_hand = None
            self._palm_latched = False
            return []
        if self._palm_latched:
            return []
        if sum(1 for h in f.hands if poses.is_open_palm(h.landmarks)) > 1:
            # Two palms: ambiguous candidate, the hold never accrues.
            self._palm_since = None
            self._palm_hand = None
            return []
        if hand.handedness != self._palm_hand or self._palm_since is None:
            # The hold is tied to one continuously tracked hand.
            self._palm_since = f.timestamp
            self._palm_hand = hand.handedness
            return []
        if f.timestamp - self._palm_since >= self._cfg.arming_hold_s:
            self._palm_since = None
            self._palm_hand = None
            self._palm_latched = True
            self._controlling = hand.handedness
            self._pointer.rebase(hand)
            self._state = SessionState.ARMED
            return self._emit(Event(kind="armed"))
        return []

    def _armed_frames(self, f: HandFrame, hand: Hand | None) -> list[Event]:
        if hand is None or hand.handedness != self._controlling:
            # Tracking loss or uncertain identity disarms; a re-shown hand
            # never auto-arms.
            self._palm_since = None  # a tracking gap never counts toward a hold
            self._pinch_entry_blocked = True  # a replacement hand must pinch afresh
            if self._lost_since is None:
                self._lost_since = f.timestamp
            if f.timestamp - self._lost_since >= self._cfg.loss_timeout_s:
                reason = "tracking lost" if hand is None else "identity uncertain"
                self._disarm(reason=reason)
                return self._emit(Event(kind="disarmed", reason=reason))
            return []
        if self._lost_since is not None:
            # Reacquisition after a gap: honor the deadline before trusting it.
            if f.timestamp - self._lost_since >= self._cfg.loss_timeout_s:
                self._disarm(reason="tracking lost")
                return self._emit(Event(kind="disarmed", reason="tracking lost"))
            self._lost_since = None
            self._pointer.rebase(hand)  # stale baseline: no jump on reacquire
        if self._last_pose in ("point", "pinch") and self._prev_pose != self._last_pose:
            self._pointer.rebase(hand)  # pose change: first frame establishes baseline
        if self._last_pose != "pinch" and self._pinch_held:
            self._pinch_held = False
            self._sink.release()
            self._last_action = "release"
            self._last_suppressed = None
            return self._emit(Event(kind="action_sent", action="release"))
        if self._last_pose == "open_palm":
            if self._palm_latched:
                return []  # continuous hold must not toggle twice
            # A fresh sustained palm hold disarms.
            if self._palm_since is None:
                self._palm_since = f.timestamp
            elif f.timestamp - self._palm_since >= self._cfg.arming_hold_s:
                self._palm_since = None
                self._palm_latched = True
                self._disarm(reason="palm hold")
                return self._emit(Event(kind="disarmed", reason="palm hold"))
            return []
        self._palm_latched = False
        self._palm_since = None
        if self._last_pose != "pinch":
            self._pinch_entry_blocked = False
        if self._last_pose == "pinch":
            if not self._pinch_held:
                if self._pinch_entry_blocked:
                    return []  # reacquired mid-pinch: press needs a fresh entry
                self._pinch_held = True
                self._last_gesture = "pinch"
                self._sink.press()
                self._last_action = "press"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="press"))
            delta = self._pointer.delta(hand)
            if delta is not None:
                self._sink.move(*delta)
                self._last_action = "drag"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="drag"))
            return []
        if self._last_pose == "point":
            delta = self._pointer.delta(hand)
            if delta is not None:
                self._sink.move(*delta)
                self._last_action = "move pointer"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="move pointer"))
        else:
            self._pointer.rebase(hand)  # freeze: fist, scroll, pinch, ambiguous
        return []

    def _release_held(self) -> None:
        # Single choke point: every interruption path releases a held pinch.
        if self._pinch_held:
            self._pinch_held = False
            self._sink.release()
            self._last_action = "release"

    def _disarm(self, reason: str) -> None:
        self._release_held()
        self._state = SessionState.STANDBY
        self._controlling = None
        self._pointer.rebase(None)
        self._palm_since = None
        self._palm_hand = None
        self._palm_latched = True  # hand must leave the pose before re-arming
        self._lost_since = None
        self._pinch_entry_blocked = False
        self._last_suppressed = reason

    def _emit(self, *events: Event) -> list[Event]:
        self._recent.extend(events)
        self._recent = self._recent[-20:]
        return list(events)

    # -- status -------------------------------------------------------------
    def status(self, now: float | None = None) -> StatusReport:
        arming = 0.0
        if self._palm_since is not None and now is not None:
            arming = min(1.0, (now - self._palm_since) / self._cfg.arming_hold_s)
        return StatusReport(
            state=self._state,
            camera_open=self._camera_open,
            arming_progress=arming,
            tracking=self._tracking,
            controlling_hand=self._controlling,
            last_pose=self._last_pose,
            last_gesture=self._last_gesture,
            last_action=self._last_action,
            last_suppressed_reason=self._last_suppressed,
            recent_events=list(self._recent),
        )
