# handOfTheKing

Control your Windows PC with hand gestures in front of the webcam. No mouse, no keyboard — make a fist with your thumb up to start controlling, and hold the pose again to stop.

## What it does

- Point with your index finger to move the pointer, pinch to click and drag
- Aim index and middle fingers to scroll, four-finger swipes to switch windows and desktops
- Right-click, open the launcher, and dictate into any app with held poses
- A live preview window shows what the camera sees and which gesture is active

See [GESTURE-MAP.md](./GESTURE-MAP.md) for the full list of gestures.

## Run

Requires Python 3.12 and a webcam.

```sh
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m gesture_control.app
```

Note: the dictation and search launcher actions shown in the demo need Wispr Flow and Flow Launcher installed on the PC.

**Demo:** [demo.mp4](./demo.mp4)
