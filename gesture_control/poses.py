"""Pose geometry from landmarks. Thresholds are initial trials; tune at desk."""

from __future__ import annotations

import math

from .model import Hand, Landmarks

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, PINKY_MCP = 13, 17

_FINGERS = {"index": (INDEX_TIP, INDEX_PIP), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}

PINCH_RATIO = 0.3
PINCH_RELEASE_RATIO = 0.36  # hysteresis: gap between the two thresholds keeps the current state
EXTENDED_RATIO = 1.15  # tip-vs-pip distance from wrist, beyond this = extended
CURLLED_RATIO = 0.95  # below this = curled
SPREAD_RATIO = 0.45  # zoom entry: every thumb/index/middle tip pair farther than this
ZOOM_RELEASE_RATIO = 0.36  # zoom hold band: tips this close end the spread pose
THUMB_OUT_RATIO = 1.0  # thumb tip farther than this from the palm center = spread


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


def _tip_pair_distances(lms: Landmarks) -> list[float]:
    scale = max(hand_scale(lms), 1e-9)
    tips = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP)
    return [_dist(lms[tips[a]], lms[tips[b]]) / scale for a, b in ((0, 1), (0, 2), (1, 2))]


def min_tip_spread(lms: Landmarks) -> float:
    """Closest thumb/index/middle tip pair, in hand scales: the spread discriminator."""
    return min(_tip_pair_distances(lms))


def mean_tip_spread(lms: Landmarks) -> float:
    """Mean pairwise tip distance, in hand scales: grows as the hand spreads, the zoom signal."""
    pairs = _tip_pair_distances(lms)
    return sum(pairs) / len(pairs)


def is_zoom_pose(lms: Landmarks) -> bool:
    """Index+middle extended, ring+pinky curled, thumb out and all tips spread apart."""
    if not (finger_extended(lms, INDEX_TIP, INDEX_PIP) and finger_extended(lms, MIDDLE_TIP, 10)):
        return False
    if any(finger_extended(lms, t, p) for name, (t, p) in _FINGERS.items() if name in ("ring", "pinky")):
        return False
    thumb_out = _dist(lms[THUMB_TIP], palm_center(lms)) / max(hand_scale(lms), 1e-9) > THUMB_OUT_RATIO
    return thumb_out and min_tip_spread(lms) > SPREAD_RATIO


def classify(lms: Landmarks) -> str:
    """Pose label for status/debug; precedence keeps ambiguous poses inert."""
    if is_open_palm(lms):
        return "open_palm"
    if is_right_click_pose(lms):  # before pinch/scroll: the thumb taps the middle finger
        return "right_click"
    if is_pinch(lms):  # before fist: a pinch curls the index toward the thumb
        return "pinch"
    if is_pinky_up(lms):
        return "pinky"
    if is_fist(lms):
        return "fist"
    if is_pointing(lms):
        return "point"
    if is_zoom_pose(lms):  # before scroll: the spread thumb separates the two
        return "zoom"
    if is_scroll_pose(lms):
        return "scroll"
    return "ambiguous"


def standby_hand(frame_hands: tuple[Hand, ...]) -> Hand | None:
    """The sole open-palm candidate with known handedness, order-independent."""
    palms = [h for h in frame_hands if h.handedness is not None and is_open_palm(h.landmarks)]
    return palms[0] if len(palms) == 1 else None


def hand_of(frame_hands: tuple[Hand, ...], controlling: str | None) -> Hand | None:
    """Pick the hand to process: the Controlling Hand when armed, else any."""
    if controlling is not None:
        matches = [h for h in frame_hands if h.handedness == controlling]
        # A unique, continuous match only: duplicates are ambiguous, not control.
        return matches[0] if len(matches) == 1 else None
    return frame_hands[0] if frame_hands else None
