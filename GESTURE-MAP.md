# Windows gesture map

**Status: Draft.** These are starting bindings for the one-hand Windows app, not fixed requirements. Use the ticket acceptance criteria to verify the Desktop Action and tune or change a binding after webcam trials. Numbers are stable so tickets and feedback can refer to them.

## Everyday controls

| # | Desktop Action | Hand Gesture |
| --- | --- | --- |
| 1 | Arm or disarm | Make a fist with the thumb up and hold it toward the webcam for about one second. Leave the pose before repeating it. |
| 2 | Move cursor | Point with the index finger and move the hand. The cursor follows relative motion, not absolute hand position. |
| 3 | Reposition hand | Raise only your pinky finger to bring the cursor to the center of the screen. Point again to resume without a jump. |
| 4 | Left-click or double-click | Tap thumb to index once for a click or twice quickly for a double-click. |
| 5 | Drag, select, or resize | Hold the thumb–index pinch, move, and release. Grab a window edge with the same gesture to resize. |
| 6 | Right-click | Tap thumb to middle finger once, with the index extended. |
| 7 | Scroll | Hold out the index and middle fingers and aim them up, down, left, or right. Scrolling repeats while you hold the angle; the pointer stays put. Curl the fingers to stop. |
| 8 | ~~Zoom~~ (cancelled 2026-12-17, ticket 06) | Start with the thumb, index, and middle fingertips spread, with the ring finger and pinky curled. Spread all three fingertips farther apart to zoom in; bring them closer together to zoom out. The pointer stays put. |

## Windows shortcuts

| # | Desktop Action | Hand Gesture |
| --- | --- | --- |
| 9 | Task View | Hold up four fingers, thumb tucked. Swipe up or down for Task View (Win+Tab, the window switcher). Show Desktop was removed 2026-12-17. |
| 10 | Switch virtual desktops | Use the same four-finger pose and swipe left or right for the previous or next virtual desktop. |
| 11 | ~~Switch apps~~ (dropped 2026-12-17, ticket 08 scope cut) | Hold up three fingers (index, middle, and ring), thumb tucked. Swipe left or up for the previous app; swipe right or down for the next app. |
| 12 | ~~Minimize, maximize, restore, or snap~~ (dropped 2026-12-17, user cut window commands) | Make an L with thumb and index. Swipe down to minimize (on a maximized window the same Win+Down restores natively), up to maximize, or left/right to snap to that side. |
| 14 | Open Flow Launcher | Hold three fingers up (index, middle, ring extended; pinky curled, thumb tucked). Fires Alt+Space once per pose entry; leaving and re-entering fires again. Distinct from pinch (thumb+index tips), right-click (thumb on middle, index out), and four (pinky also up). |

## Wispr Flow dictation

| # | Desktop Action | Hand Gesture |
| --- | --- | --- |
| 13 | Toggle dictation with Wispr Flow | Focus a text field and flash the pose — middle, ring and pinky up, index and thumb tucked — holding it about half a second: dictation starts. Leave the pose, then flash it again to stop; Flow inserts what it heard. The app presses Caps Lock on start and releases it on stop; an interruption (pause, disarm, tracking loss, camera error) also releases it. Between the two toggles every other pose is inert — no clicks, drags, scrolls, swipes, or pointer motion — so the hand cannot accidentally act mid-dictation; thumb-up (disarm) still works. |

## Transition rules and first checks

- A swipe commits to one action and ignores the return motion. A held pose does not repeat a discrete command.
- Select scroll or zoom by the **starting pose**. Once the three-finger zoom is recognized, bringing the fingertips together must not trigger a click, drag, or scroll. The Windows three-finger swipe instead starts with the thumb tucked.
- Apart from arming, input requires Armed control and the Controlling Hand. See the [spec](.scratch/windows-gesture-control/spec.md) for disarming, cancellation, and privacy behavior. Pausing the camera does not mute Wispr Flow.
- First test whether the webcam reliably distinguishes **6 (right-click)**, **8 (zoom)**, and **13 (dictation)** from other poses. Repeat the checks at bed distance. Use the live debug view to compare detected pose, recognized gesture, and Desktop Action or suppression.
