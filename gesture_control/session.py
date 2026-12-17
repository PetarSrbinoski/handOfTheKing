"""ControlSession: the complete control session — the spec's test boundary.

Drive it with synthetic HandFrames; observe state, camera availability, and
effects delivered to the InputSink. One session owns arming, Controlling Hand
ownership, safe release, and status reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import poses
from .pointer import RelativePointer
from .sinks import InputSink
from .model import Event, Hand, HandFrame, Landmarks, SessionState, StatusReport



@dataclass
class SessionConfig:
    arming_hold_s: float = 1.0  # initial trial; tune at desk
    loss_timeout_s: float = 0.4
    double_click_window_s: float = 0.35  # second press within this of the first = double-click
    pointer_gain: float = 2.0
    pointer_deadzone: float = 0.005
    max_frame_jump: float = 0.25  # larger same-label jump = replacement hand
    swipe_threshold: float = 0.07  # wrist travel that commits a swipe; tune at desk
    dictation_hold_s: float = 0.5  # "call me" must persist this long before push-to-talk
    dictation_wobble_s: float = 0.25  # a brief pose flicker keeps the entry hold this long


_SWIPE_POSES = ("four",)
# One committed combo per pose entry: pose -> screen direction -> (action, keys).
_SWIPES: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "four": {
        "up": ("task_view", ("win", "tab")),
        "down": ("task_view", ("win", "tab")),  # Show Desktop cut 2026-12-17: down opens the window switcher
        "left": ("prev_desktop", ("win", "ctrl", "left")),
        "right": ("next_desktop", ("win", "ctrl", "right")),
    },
}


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
        self._latched_hand: str | None = None  # the hand that set the latch
        self._hold_wrist: tuple[float, float] | None = None  # standby hold continuity
        self._palm_hand: str | None = None
        self._prev_pose: str | None = None
        self._centered_pinky = False  # one warp per pinky entry; reset on pose change
        self._last_press_time: float | None = None  # double-click window anchor
        self._moved_since_press = False  # pointer motion between presses disqualifies
        self._right_engaged = False  # right-click fired; a repeat needs a fresh entry
        self._launcher_engaged = False  # Alt+Space fired once per launcher entry
        self._swipe_anchor: tuple[float, float] | None = None  # wrist at swipe-pose entry
        self._swipe_done = False  # one committed command per pose entry
        self._pinch_held = False
        self._pinch_entry_blocked = False  # set after a gap: no press without fresh entry
        self._dictating = False  # Caps Lock is down (Flow push-to-talk active)
        self._dictate_since: float | None = None  # dictate-pose hold anchor
        self._dictate_gap_since: float | None = None  # wobble grace anchor for the entry hold
        self._dictate_blocked = False  # an interruption ended dictation: fresh entry needed
        self._dictate_off_guard = False  # toggled off: the pose must leave before the next toggle
        self._lost_since: float | None = None
        self._tracking = "none"
        self._ctrl_pos: tuple[float, float] | None = None
        self._pointer = RelativePointer(gain=self._cfg.pointer_gain, deadzone=self._cfg.pointer_deadzone)
        self._scroll_at: float | None = None
        self._scroll_direction = (0, 0)
        self._last_pose: str | None = None
        self._last_gesture: str | None = None
        self._last_action: str | None = None
        self._last_suppressed: str | None = None
        self._last_scroll: tuple[float, float] | None = None
        self._recent: list[Event] = []

    # -- manual controls ----------------------------------------------------
    @property
    def state(self) -> SessionState:
        return self._state

    def pause(self) -> list[Event]:
        if self._state is SessionState.PAUSED or self._closed:
            return []
        self._sink.stop_motion()
        self._release_held()
        self._camera_open = False
        self._state = SessionState.PAUSED
        self._palm_since = None
        self._palm_hand = None
        # The palm latch survives pause: an uninterrupted hold must not re-arm.
        self._pinch_entry_blocked = False
        self._controlling = None
        self._lost_since = None  # a pause must not carry a stale loss deadline
        self._ctrl_pos = None
        self._hold_wrist = None
        self._centered_pinky = False
        self._right_engaged = True  # resume must not re-fire a held right-click
        self._launcher_engaged = True  # resume must not re-fire a held launcher pose
        self._swipe_anchor = None
        self._swipe_done = False
        self._last_press_time = None
        self._stop_scroll()
        return self._emit(Event(kind="paused"), Event(kind="camera_closed"))

    def resume(self, reopened: bool = True) -> list[Event]:
        if self._state is not SessionState.PAUSED or self._closed:
            return []
        self._camera_open = True
        self._state = SessionState.STANDBY
        events = [Event(kind="resumed")]
        if reopened:  # only claim a reopen when the camera actually reopened
            events.append(Event(kind="camera_reopened"))
        return self._emit(*events)

    def on_camera_error(self) -> list[Event]:
        if self._closed:
            return []
        self._camera_open = False
        self._disarm(reason="camera error")
        return self._emit(Event(kind="camera_error"))

    def on_camera_recovered(self) -> list[Event]:
        self._camera_open = True
        return self._emit(Event(kind="camera_reopened"))

    def shutdown(self) -> list[Event]:
        if self._closed:
            return []
        self._sink.stop_motion()
        self._release_held()
        self._stop_scroll()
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
        # thumb-up hold with known handedness can arm. The candidate is the
        # sole thumb-up hand in the frame, regardless of detection order.
        palm = poses.standby_hand(f.hands)
        if palm is None:
            if hand is not None and self._last_pose in (
                "point", "pinch", "scroll", "fist", "pinky", "right_click", "four", "thumb_up", "launcher"
            ):
                self._last_suppressed = "not armed"
            self._palm_since = None
            self._palm_hand = None
            self._hold_wrist = None
            # The latch survives unless the latched hand broke pose or was lost;
            # a second thumb-up in the frame is not a pose break.
            if self._latched_hand is not None:
                seen = [h for h in f.hands if h.handedness == self._latched_hand]
                if not seen or any(not poses.is_thumb_up(h.landmarks) for h in seen):
                    self._palm_latched = False
                    self._latched_hand = None
            return []
        if self._palm_latched:
            return []
        wrist = (palm.landmarks[0][0], palm.landmarks[0][1])
        jumped = (
            self._hold_wrist is not None
            and math.hypot(
                wrist[0] - self._hold_wrist[0], wrist[1] - self._hold_wrist[1]
            )
            > self._cfg.max_frame_jump
        )
        if palm.handedness != self._palm_hand or self._palm_since is None or jumped:
            # The hold is tied to one continuously tracked hand, in one place.
            self._palm_since = f.timestamp
            self._palm_hand = palm.handedness
            self._hold_wrist = wrist
            return []
        self._hold_wrist = wrist
        if f.timestamp - self._palm_since >= self._cfg.arming_hold_s:
            self._palm_since = None
            self._palm_hand = None
            self._hold_wrist = None
            self._palm_latched = True
            self._latched_hand = palm.handedness
            self._controlling = palm.handedness
            self._ctrl_pos = (palm.landmarks[0][0], palm.landmarks[0][1])  # wrist: pose-invariant
            self._pointer.rebase(palm, f.timestamp)
            self._state = SessionState.ARMED
            return self._emit(Event(kind="armed"))
        return []

    def _armed_frames(self, f: HandFrame, hand: Hand | None) -> list[Event]:
        if self._last_pose != self._prev_pose:
            self._sink.stop_motion()
            self._centered_pinky = False  # a new pose entry may center once
            if hand is not None and self._last_pose in _SWIPE_POSES:
                self._swipe_anchor = (hand.landmarks[0][0], hand.landmarks[0][1])
            else:
                if self._swipe_anchor is not None and not self._swipe_done:
                    self._last_suppressed = "swipe not committed"
                self._swipe_anchor = None
            self._swipe_done = False
        if self._last_pose != "right_click":
            self._right_engaged = False
        if self._last_pose != "launcher":
            self._launcher_engaged = False
        if self._last_pose != "scroll" or self._pinch_held:
            self._stop_scroll()
        if hand is None or hand.handedness != self._controlling:
            # Tracking loss or uncertain identity disarms; a re-shown hand
            # never auto-arms.
            self._palm_since = None  # a tracking gap never counts toward a hold
            self._palm_latched = False  # a lost hand interrupts the hold too
            self._latched_hand = None
            self._hold_wrist = None
            self._pinch_entry_blocked = True  # a replacement hand must pinch afresh
            self._right_engaged = True  # reacquired hand must leave the pose to repeat
            self._launcher_engaged = True  # reacquired hand must leave the pose to repeat
            self._swipe_anchor = None  # a lost hand cannot anchor or resume a swipe
            self._swipe_done = False
            if self._lost_since is None:
                self._lost_since = f.timestamp
                self._release_held()  # ownership uncertain: drop any held button
            if f.timestamp - self._lost_since >= self._cfg.loss_timeout_s:
                reason = "tracking lost" if hand is None else "identity uncertain"
                self._disarm(reason=reason)
                return self._emit(Event(kind="disarmed", reason=reason))
            return []
        # Continuity anchor is the wrist: the index tip moves a lot when the
        # pose changes (extended vs curled), which would fake a replacement.
        tip = (hand.landmarks[0][0], hand.landmarks[0][1])
        if self._lost_since is not None:
            # Reacquisition after a gap: honor the deadline, then check that
            # the wrist is still where the loss left it before trusting it.
            if f.timestamp - self._lost_since >= self._cfg.loss_timeout_s:
                self._disarm(reason="tracking lost")
                return self._emit(Event(kind="disarmed", reason="tracking lost"))
            if self._ctrl_pos is not None and math.hypot(
                tip[0] - self._ctrl_pos[0], tip[1] - self._ctrl_pos[1]
            ) > self._cfg.max_frame_jump:
                self._disarm(reason="hand replaced")
                return self._emit(Event(kind="disarmed", reason="hand replaced"))
            self._lost_since = None
            self._pointer.rebase(hand, f.timestamp)  # stale baseline: no jump on reacquire
            self._ctrl_pos = tip  # post-gap position accepted with fresh baselines
        elif self._ctrl_pos is not None and math.hypot(
            tip[0] - self._ctrl_pos[0], tip[1] - self._ctrl_pos[1]
        ) > self._cfg.max_frame_jump:
            # Same label, impossible jump: a replacement hand, not the original.
            self._disarm(reason="hand replaced")
            return self._emit(Event(kind="disarmed", reason="hand replaced"))
        else:
            self._ctrl_pos = tip
        if self._last_pose in ("point", "pinch") and self._prev_pose != self._last_pose:
            self._pointer.rebase(hand, f.timestamp)  # first frame establishes baseline
            if self._last_pose == "point":
                self._last_gesture = "recenter"  # pointer baseline reset, debug-visible
        if self._last_pose in ("open_palm", "point", "scroll", "fist", "pinky", "right_click", "four", "thumb_up", "launcher"):
            # A verified non-pinch pose opens fresh pinch entry again.
            self._pinch_entry_blocked = False
        if self._pinch_held and (
            self._last_pose == "right_click"  # gesture changed: the thumb stays near the middle, so the gap alone cannot release
            or poses.pinch_gap(hand.landmarks) > poses.PINCH_RELEASE_RATIO
        ):
            # Hysteresis band keeps a jittery gap from releasing and re-pressing.
            self._pinch_held = False
            self._sink.release()
            self._last_action = "release"
            self._last_suppressed = None
            return self._emit(Event(kind="action_sent", action="release"))
        pose = self._last_pose
        if pose != "dictate":
            self._dictate_off_guard = False
            self._dictate_blocked = False  # leaving the pose re-enables a fresh dictation toggle
            if not self._dictating and self._dictate_since is not None:
                # entry-hold wobble grace: a brief flicker keeps the hold anchor alive
                if self._dictate_gap_since is None:
                    self._dictate_gap_since = f.timestamp
                if f.timestamp - self._dictate_gap_since >= self._cfg.dictation_wobble_s:
                    self._dictate_since = None
                    self._dictate_gap_since = None
        if self._dictating and pose not in ("dictate", "thumb_up"):
            # Lockout: between the toggles, no other pose may click, drag, scroll,
            # swipe, or move the pointer. Only thumb_up (disarm) still acts.
            self._last_suppressed = "dictation active"
            return []
        if hand is not None and pose == "four":
            return self._swipe(hand, pose)
        if self._last_pose == "thumb_up":
            if self._palm_latched:
                return []  # continuous hold must not toggle twice
            # A fresh sustained thumb-up hold disarms.
            if self._palm_since is None:
                self._palm_since = f.timestamp
            elif f.timestamp - self._palm_since >= self._cfg.arming_hold_s:
                self._palm_since = None
                self._palm_latched = True
                self._disarm(reason="thumb-up hold")
                return self._emit(Event(kind="disarmed", reason="thumb-up hold"))
            return []
        self._palm_latched = False
        self._latched_hand = None
        self._palm_since = None
        if self._last_pose == "pinch" or self._pinch_held:
            if not self._pinch_held:
                if self._pinch_entry_blocked:
                    self._last_suppressed = "pinch entry blocked"  # reacquired mid-pinch
                    return []  # press needs a fresh entry
                self._pinch_held = True
                double = (
                    self._last_press_time is not None
                    and f.timestamp - self._last_press_time <= self._cfg.double_click_window_s
                    and not self._moved_since_press
                )
                self._last_press_time = f.timestamp
                self._moved_since_press = False
                self._last_gesture = "double_click" if double else "pinch"
                self._sink.press()
                self._last_action = "press"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="press"))
            return self._move_pointer(hand, f.timestamp, "drag")
        if self._last_pose == "right_click":
            return self._right_click()
        if self._last_pose == "launcher":
            if self._launcher_engaged:
                return []  # a held pose fires once; an interruption needs a fresh entry
            self._launcher_engaged = True
            self._sink.shortcut("alt", "space")  # Flow Launcher; not running = keys go nowhere
            self._last_gesture = "launcher"
            self._last_action = "flow_launcher"
            self._last_suppressed = None
            return self._emit(Event(kind="action_sent", action="flow_launcher"))
        if self._last_pose == "dictate":
            self._dictate_gap_since = None  # the pose is present: no wobble grace to track
            if self._dictate_blocked:
                self._last_suppressed = "dictation blocked"  # an interruption needs a fresh entry
                return []
            if self._dictate_since is None:
                self._dictate_since = f.timestamp
                return []
            if self._dictate_off_guard:
                return []  # toggled off: the pose must leave before the next toggle
            if f.timestamp - self._dictate_since < self._cfg.dictation_hold_s:
                return []
            self._dictate_since = None
            if self._dictating:
                self._dictating = False
                self._dictate_off_guard = True
                self._sink.key_up("caps")
                self._last_action = "dictate_end"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="dictate_end"))
            self._dictating = True
            self._dictate_off_guard = True  # the pose must leave before the next toggle
            self._sink.key_down("caps")  # Flow push-to-talk; recognition is Flow's cue
            self._last_gesture = "dictation"
            self._last_action = "dictate_start"
            self._last_suppressed = None
            return self._emit(Event(kind="action_sent", action="dictate"))
        if self._last_pose == "scroll":
            return self._scroll(hand, f.timestamp)
        if self._last_pose == "point":
            return self._move_pointer(hand, f.timestamp, "move pointer")
        if self._last_pose == "pinky":
            if not self._centered_pinky:
                # One warp per pinky entry: a held pose must not repeat a command.
                self._release_held()  # never warp with a button down
                self._sink.center()
                self._centered_pinky = True
                self._last_gesture = "recenter"
                self._last_action = "center"
                self._last_suppressed = None
                return self._emit(Event(kind="action_sent", action="center"))
            return []  # held pinky keeps the cursor centered
        return []  # other poses are inert; pointing rebases on return

    def _swipe(self, hand: Hand, pose: str) -> list[Event]:
        """One committed swipe per pose entry; the return motion is ignored."""
        if self._swipe_done or self._swipe_anchor is None:
            return []
        wrist = (hand.landmarks[0][0], hand.landmarks[0][1])
        dx = -(wrist[0] - self._swipe_anchor[0])  # mirror camera x like the pointer
        dy = wrist[1] - self._swipe_anchor[1]  # y grows down: +dy = hand moved down
        if max(abs(dx), abs(dy)) < self._cfg.swipe_threshold:
            return []
        self._swipe_done = True
        if abs(dy) >= abs(dx):
            direction = "up" if dy < 0 else "down"
        else:
            direction = "left" if dx < 0 else "right"
        action, keys = _SWIPES[pose][direction]
        self._sink.shortcut(*keys)
        self._last_gesture = f"swipe_{direction}"
        self._last_action = action
        self._last_suppressed = None
        return self._emit(Event(kind="action_sent", action=action))

    def _right_click(self) -> list[Event]:
        if self._right_engaged:
            return []  # a held pose fires once; an interruption needs a fresh entry
        self._right_engaged = True
        self._sink.right_click()
        self._last_gesture = "right_click"
        self._last_action = "right_click"
        self._last_suppressed = None
        return self._emit(Event(kind="action_sent", action="right_click"))

    def _move_pointer(self, hand: Hand, now: float, action: str) -> list[Event]:
        delta = self._pointer.delta(hand, now)
        if delta is None:
            self._sink.stop_motion()
            return []
        if not self._sink.move(*delta):
            self._last_suppressed = "motion below one pixel"
            return []
        self._moved_since_press = True
        self._last_action = action
        self._last_suppressed = None
        return self._emit(Event(kind="action_sent", action=action))

    def _scroll(self, hand: Hand, now: float) -> list[Event]:
        direction = poses.scroll_direction(hand.landmarks)
        if direction == (0, 0):
            self._stop_scroll()
            self._last_suppressed = "scroll direction unclear"
            return []
        if self._scroll_at is None:
            self._scroll_at = now
            self._scroll_direction = direction
            self._last_suppressed = "scroll below wheel step"
            return []
        # Cap elapsed time so a stalled frame cannot send a burst of wheel steps.
        detents = 4 * min(max(now - self._scroll_at, 0.0), 0.1)
        self._scroll_at = now
        dy, dx = direction
        changed_y = dy != self._scroll_direction[0]
        changed_x = dx != self._scroll_direction[1]
        self._scroll_direction = direction
        if changed_y or changed_x:
            # Only restart the axis that changed; the other may still be held.
            self._sink.reset_scroll(vertical=changed_y, horizontal=changed_x)
        steps = self._sink.scroll(0 if changed_y else dy * detents, 0 if changed_x else dx * detents)
        if steps == (0, 0):
            self._last_suppressed = "scroll below wheel step"
            return []
        self._last_scroll = steps
        self._last_gesture = "scroll"
        self._last_action = "scroll"
        self._last_suppressed = None
        return self._emit(Event(kind="action_sent", action="scroll"))

    def _stop_scroll(self) -> None:
        if self._scroll_at is not None:
            self._sink.reset_scroll()
            self._scroll_at = None
            self._last_scroll = None

    def _release_held(self) -> None:
        # Single choke point: every interruption path releases a held pinch.
        if self._pinch_held:
            self._pinch_held = False
            self._sink.release()
            self._last_action = "release"
        if self._dictating:
            self._dictating = False
            self._dictate_since = None
            self._dictate_gap_since = None
            self._dictate_off_guard = False
            self._dictate_blocked = True  # an interruption needs a fresh entry, not a resume
            self._sink.key_up("caps")
            self._last_action = "dictate_end"

    def _disarm(self, reason: str) -> None:
        controlling = self._controlling
        latched = reason == "thumb-up hold"  # only a pose-preserving disarm latches
        self._sink.stop_motion()
        self._release_held()
        self._state = SessionState.STANDBY
        self._controlling = None
        self._pointer.rebase(None)
        self._stop_scroll()
        self._palm_since = None
        self._palm_hand = None
        self._palm_latched = latched
        self._latched_hand = controlling if latched else None
        self._hold_wrist = None
        self._lost_since = None
        self._pinch_entry_blocked = False
        self._ctrl_pos = None
        self._centered_pinky = False
        self._right_engaged = True
        self._launcher_engaged = True
        self._swipe_anchor = None
        self._swipe_done = False
        self._last_press_time = None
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
            last_scroll=self._last_scroll,
            key_held=self._dictating,
            recent_events=list(self._recent),
        )
