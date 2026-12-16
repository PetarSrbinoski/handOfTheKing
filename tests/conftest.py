"""Synthetic hand frames for control-session tests.

The spec's single test boundary is a complete control session driven with
synthetic inputs; these helpers fabricate plausible 21-landmark hands so tests
assert outcomes (state, sink effects), not landmark internals.
"""

from __future__ import annotations

from gesture_control.model import Hand, HandFrame

# Synthetic hand geometry (normalized image coords, y grows downward).
# Wrist near bottom-center; fingers point up when extended.
_WRIST = (0.50, 0.85)
_MCP_X = {"index": 0.42, "middle": 0.47, "ring": 0.52, "pinky": 0.57}
_MCP_Y = 0.70
_THUMB = [(0.44, 0.82), (0.40, 0.76), (0.37, 0.72), (0.34, 0.68)]  # CMC..TIP extended


def _finger(name: str, extended: bool) -> list[tuple[float, float]]:
    x = _MCP_X[name]
    mcp = (x, _MCP_Y)
    if extended:
        return [mcp, (x, 0.62), (x, 0.54), (x, 0.46)]
    return [mcp, (x, 0.62), (x, 0.70), (x, 0.74)]


def make_hand(pose: str, handedness: str | None = "Right") -> Hand:
    """Build one 21-landmark hand.

    Poses: open_palm (four fingers extended), fist (all four curled),
    point (index only), scroll (index+middle), pinch (thumb-index tips
    together, other fingers curled), pinky (pinky only), right_click (index
    extended, thumb taps the middle tip), four (four fingers extended, thumb
    tucked), thumb_up (curled fist, thumb raised above the knuckles), launcher
    (index+middle+ring up, pinky curled), and dictate (middle+ring+pinky up,
    index tucked).
    """
    fingers_index: list[tuple[float, float]] | None = None
    custom: dict[str, list[tuple[float, float]]] = {}
    if pose == "open_palm":
        fingers = {n: True for n in _MCP_X}
        thumb = _THUMB
    elif pose == "fist":
        fingers = {n: False for n in _MCP_X}
        # Thumb tip stays clear of the curled index tip: a fist is not a pinch.
        thumb = [(0.44, 0.82), (0.41, 0.79), (0.38, 0.76), (0.35, 0.73)]
    elif pose == "pinky":
        fingers = {"index": False, "middle": False, "ring": False, "pinky": True}
        thumb = [(0.44, 0.82), (0.41, 0.79), (0.38, 0.76), (0.35, 0.73)]
    elif pose == "point":
        fingers = {"index": True, "middle": False, "ring": False, "pinky": False}
        thumb = [(0.44, 0.82), (0.41, 0.77), (0.40, 0.74), (0.40, 0.72)]
    elif pose == "scroll":
        fingers = {"index": True, "middle": True, "ring": False, "pinky": False}
        thumb = [(0.44, 0.82), (0.41, 0.77), (0.40, 0.74), (0.40, 0.72)]
    elif pose == "right_click":
        fingers = {"index": True, "middle": True, "ring": False, "pinky": False}
        # Thumb tip lands on the extended middle tip; index stays extended.
        thumb = [(0.44, 0.82), (0.455, 0.72), (0.47, 0.60), (0.485, 0.465)]
    elif pose == "four":
        fingers = {n: True for n in _MCP_X}
        # Thumb tucked across the palm: tip nearer the wrist than the IP joint.
        thumb = [(0.44, 0.82), (0.42, 0.78), (0.40, 0.75), (0.41, 0.77)]
    elif pose == "thumb_up":
        fingers = {n: False for n in _MCP_X}
        # Thumb straight up from the palm side: tip well above the knuckles.
        thumb = [(0.44, 0.82), (0.43, 0.74), (0.42, 0.66), (0.41, 0.58)]
    elif pose == "launcher":
        # Search pose: index, middle and ring up; pinky curled, thumb tucked.
        fingers = {"index": True, "middle": True, "ring": True, "pinky": False}
        thumb = [(0.44, 0.82), (0.42, 0.78), (0.40, 0.75), (0.41, 0.77)]
    elif pose == "dictate":
        # Dictation toggle: middle, ring and pinky up; index and thumb tucked.
        # Thumb tip stays clear of the curled index tip: not a pinch.
        fingers = {"index": False, "middle": True, "ring": True, "pinky": True}
        thumb = [(0.44, 0.82), (0.41, 0.79), (0.38, 0.76), (0.35, 0.73)]
    elif pose == "pinch":
        fingers = {"index": False, "middle": False, "ring": False, "pinky": False}
        # Index curls back toward the thumb; tips meet outside the palm.
        thumb = [(0.44, 0.82), (0.41, 0.76), (0.39, 0.70), (0.385, 0.645)]
        fingers_index = [(0.42, 0.70), (0.415, 0.655), (0.40, 0.635), (0.39, 0.64)]
    else:
        raise ValueError(pose)

    landmarks: list[tuple[float, float, float]] = [_WRIST + (0.0,)]
    landmarks += [(x, y, 0.0) for (x, y) in thumb]
    if fingers_index is not None:
        landmarks += [(x, y, 0.0) for (x, y) in fingers_index]
    else:
        landmarks += [(x, y, 0.0) for (x, y) in _finger("index", fingers["index"])]
    for name in ("middle", "ring", "pinky"):
        points = custom.get(name) or _finger(name, fingers[name])
        landmarks += [(x, y, 0.0) for (x, y) in points]
    assert len(landmarks) == 21
    return Hand(landmarks=tuple(landmarks), handedness=handedness)


def frame(*hands: Hand, t: float = 0.0) -> HandFrame:
    return HandFrame(hands=hands, timestamp=t)


def shift(hand: Hand, dx: float, dy: float) -> Hand:
    """Translate every landmark (simulates hand motion)."""
    return Hand(
        landmarks=tuple((x + dx, y + dy, z) for (x, y, z) in hand.landmarks),
        handedness=hand.handedness,
    )
