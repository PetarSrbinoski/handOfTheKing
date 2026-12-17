# AGENTS.md

Webcam gesture control for Windows: one hand in front of the laptop webcam
drives the mouse, scrolling, and shortcuts (MediaPipe hand landmarks →
pynput/ctypes input). Python 3.11–3.12.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; on other shells: source .venv/bin/activate
pip install -r requirements.txt
pip install pytest mypy         # dev tools, not runtime deps
```

The dependency pins are deliberate: `mediapipe==0.10.21` is the last release
with the legacy `mp.solutions` API this code uses, and opencv must stay on 4.x
for its numpy 1.x. Do not upgrade either without a migration.

## Run

```bash
python -m gesture_control.app   # debug window; keys: p pause, r resume, q quit
```

## Test

```bash
python -m pytest                # headless; no camera or Windows needed
python -m mypy                  # strict mode; must stay clean
```

Tests drive `ControlSession` with synthetic `HandFrame`s. `cv2`, `mediapipe`,
`pynput`, `tkinter`, and `PIL` are imported lazily so the suite runs on any
machine — keep those imports lazy.

## Where things live

| Path | Role |
| --- | --- |
| `gesture_control/session.py` | all gesture logic (`ControlSession`); the test boundary |
| `gesture_control/poses.py` | landmark geometry → pose labels; tuned ratios live here |
| `gesture_control/pointer.py` | relative cursor motion: smoothing, deadzone, gain |
| `gesture_control/sinks.py` | `InputSink` protocol + the Windows implementation |
| `gesture_control/capture.py` | camera + MediaPipe (runtime only) |
| `gesture_control/app.py` | wiring + the frame loop |
| `gesture_control/view.py` | tkinter debug view |
| `GESTURE-MAP.md` | user-facing gesture list — update it when gestures change |

## Rules

- Gesture behavior changes go in `session.py`/`poses.py`, with tests in the
  matching `tests/test_*.py`; tuning values belong in `SessionConfig`, not
  inline.
- A held pose fires once; re-firing requires the pose to leave first. Keep
  that invariant.
- No new dependencies; no eager imports of runtime-only packages.
