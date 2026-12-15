"""Pose geometry from landmarks. Thresholds are initial trials; tune at desk."""

from __future__ import annotations

import math

from .model import Hand, Landmarks

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, PINKY_MCP = 13, 17

_FINGERS = {"index": (INDEX_TIP, INDEX_PIP), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}

PINCH_RATIO = 0.3
PINCH_RELEASE_RATIO = 0.36  # hysteresis: gap between the two thresholds keeps the current state
EXTENDED_RATIO = 1.15  # tip-vs-pip distance from wrist, beyond this = extended
CURLLED_RATIO = 0.95  # below this = curled


def _dist(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def hand_scale(lms: tuple[tuple[float, float, float], ...]) -> float:
    return _dist(lms[WRIST], lms[MIDDLE_MCP])


def finger_extended(lms: Landmarks, tip: int, pip: int) -> bool:
    wrist = lms[WRIST]
    return _dist(lms[tip], wrist) / max(_dist(lms[pip], wrist), 1e-9) > EXTENDED_RATIO


def all_fingers_curled(lms: Landmarks) -> bool:
    return all(not finger_extended(lms, t, p) for (t, p) in _FINGERS.values())


def is_open_palm(lms: Landmarks) -> bool:
    return all(finger_extended(lms, t, p) for (t, p) in _FINGERS.values())


def is_fist(lms: Landmarks) -> bool:
    return all_fingers_curled(lms)


def is_thumb_up(lms: Landmarks) -> bool:
    """Curled fist with the thumb tip clearly above the knuckles: the toggle pose.

    The height gate keeps a plain fist (thumb tucked at palm level) inert.
    """
    return (
        thumb_extended(lms)
        and all_fingers_curled(lms)
        and lms[THUMB_TIP][1] < lms[MIDDLE_MCP][1] - hand_scale(lms) / 2
    )


def thumb_extended(lms: Landmarks) -> bool:
    return _dist(lms[THUMB_TIP], lms[WRIST]) / max(_dist(lms[THUMB_IP], lms[WRIST]), 1e-9) > EXTENDED_RATIO


def is_four_pose(lms: Landmarks) -> bool:
    """Four fingers up, thumb tucked: the Task View / desktop-switch pose."""
    return all(finger_extended(lms, t, p) for (t, p) in _FINGERS.values()) and not thumb_extended(lms)


def is_pinky_up(lms: Landmarks) -> bool:
    return finger_extended(lms, 20, 18) and all(
        not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name != "pinky"
    )


def is_pointing(lms: Landmarks) -> bool:
    return finger_extended(lms, INDEX_TIP, INDEX_PIP) and all(
        not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name != "index"
    )


def is_scroll_pose(lms: Landmarks) -> bool:
    return finger_extended(lms, INDEX_TIP, INDEX_PIP) and finger_extended(lms, MIDDLE_TIP, 10) and all(
        not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name in ("ring", "pinky")
    )


def scroll_direction(lms: Landmarks) -> tuple[int, int]:
    """Screen-space (down, right) direction from the two extended fingers."""
    i, m = lms[INDEX_TIP], lms[MIDDLE_TIP]
    a, b = lms[INDEX_MCP], lms[MIDDLE_MCP]
    x = -((i[0] - a[0]) + (m[0] - b[0]))  # mirror camera x like the pointer
    y = (i[1] - a[1]) + (m[1] - b[1])
    cutoff = 0.5 * math.hypot(x, y)  # suppress small off-axis tilts
    return (int(y > cutoff) - int(y < -cutoff), int(x > cutoff) - int(x < -cutoff))


def palm_center(lms: Landmarks) -> tuple[float, float]:
    xs = [lms[i][0] for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)]
    ys = [lms[i][1] for i in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)]
    return (sum(xs) / 4, sum(ys) / 4)


def pinch_gap(lms: Landmarks) -> float:
    """Thumb-tip to index-tip distance in hand scales (distance-normalized)."""
    return _dist(lms[THUMB_TIP], lms[INDEX_TIP]) / max(hand_scale(lms), 1e-9)


def is_pinch(lms: Landmarks) -> bool:
    return pinch_gap(lms) < PINCH_RATIO


def thumb_middle_gap(lms: Landmarks) -> float:
    return _dist(lms[THUMB_TIP], lms[MIDDLE_TIP]) / max(hand_scale(lms), 1e-9)


def is_right_click_pose(lms: Landmarks) -> bool:
    """Index extended, thumb tapped onto the middle tip, ring+pinky curled."""
    return (
        finger_extended(lms, INDEX_TIP, INDEX_PIP)
        and thumb_middle_gap(lms) < PINCH_RATIO
        and all(
            not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name in ("ring", "pinky")
        )
    )


def is_dictation_pose(lms: Landmarks) -> bool:
    """Thumb and pinky extended, index/middle/ring curled: the "call me" pose.

    The thumb tip must sit above the knuckles: a plain pinky-up hand with the
    thumb loose at palm level is the recentre pose, not dictation.
    """
    return (
        thumb_extended(lms)
        and lms[THUMB_TIP][1] < lms[MIDDLE_MCP][1]
        and finger_extended(lms, 20, 18)
        and all(
            not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name in ("index", "middle", "ring")
        )
    )


def is_launcher_pose(lms: Landmarks) -> bool:
    """Thumb and middle extended, index/ring/pinky curled: the Flow Launcher pose."""
    return thumb_extended(lms) and finger_extended(lms, MIDDLE_TIP, 10) and all(
        not finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name != "middle"
    )


def classify(lms: Landmarks) -> str:
    """Pose label for status/debug; precedence keeps ambiguous poses inert."""
    if is_four_pose(lms):  # before open_palm: the tucked thumb tells them apart
        return "four"
    if is_open_palm(lms):
        return "open_palm"
    if is_right_click_pose(lms):  # before pinch/scroll: the thumb taps the middle finger
        return "right_click"
    if is_launcher_pose(lms):  # before pinch: the index is curled away from the thumb
        return "launcher"
    if is_pinch(lms):  # before fist: a pinch curls the index toward the thumb
        return "pinch"
    if is_dictation_pose(lms):  # before pinky: the raised thumb tells "call me" from recentre
        return "dictate"
    if is_pinky_up(lms):
        return "pinky"
    if is_thumb_up(lms):  # before fist: the raised thumb makes this the toggle, not an inert fist
        return "thumb_up"
    if is_fist(lms):
        return "fist"
    if is_pointing(lms):
        return "point"
    if is_scroll_pose(lms):
        return "scroll"
    return "ambiguous"


def standby_hand(frame_hands: tuple[Hand, ...]) -> Hand | None:
    """The sole thumb-up candidate with known handedness, order-independent."""
    candidates = [h for h in frame_hands if h.handedness is not None and is_thumb_up(h.landmarks)]
    return candidates[0] if len(candidates) == 1 else None


def hand_of(frame_hands: tuple[Hand, ...], controlling: str | None) -> Hand | None:
    """Pick the hand to process: the Controlling Hand when armed, else any."""
    if controlling is not None:
        matches = [h for h in frame_hands if h.handedness == controlling]
        # A unique, continuous match only: duplicates are ambiguous, not control.
        return matches[0] if len(matches) == 1 else None
    return frame_hands[0] if frame_hands else None
