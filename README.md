# screen touch

Control a projected screen with a finger pinch, using the laptop webcam.

Built with OpenCV and the MediaPipe Tasks hand landmarker.

## Status

| Phase | What it does | State |
| --- | --- | --- |
| 1 | Hand tracking and the live pinch value. | Done |
| 2 | Calibration (4 corners, homography) and cursor movement. | Done |
| 3 | Click and drag. | Done |

## Run

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the dependencies for you.

```bash
uv run python -m screen_touch
```

The first run downloads the hand model (about 8 MB) into `models/`.

If more than one camera is connected (for example the laptop camera and an iPhone), the program lists them and asks which one to use:

```
Cameras:
  0: iPhone Camera
  1: FaceTime HD Camera
Which camera? [1]:
```

Type the number and press Enter. Pressing Enter alone picks the camera you used last time. Camera names are shown on macOS; on Windows and Linux they appear as `Camera 0`, `Camera 1`.

If more than one screen is connected, it also asks which screen you want to control.

Options:

| Option | Meaning |
| --- | --- |
| `--camera 1` | Use this camera index and skip the question. |
| `--width 1280 --height 720` | Requested camera resolution. |
| `--no-window` | Print the values in the terminal instead of showing the preview. |
| `--no-mouse` | Track only. Never move the mouse. |

## Calibration

Calibration tells the program where the screen is in the camera picture. The program asks for it at startup when the screen is not calibrated yet. Press `r` in the preview window to do it again.

1. A page with 4 round targets fills the screen. The camera picture is shown in the middle, with your hand drawn on it when it is seen.
2. Point the camera so it sees all 4 targets.
3. Record the targets in order: 1 (top left), 2 (top right), 3 (bottom right), 4 (bottom left). For each one, either:
   - go to the screen, pinch on the target and hold for about a second, or
   - click the target in the camera picture with the mouse. A magnifier under the pointer helps you aim.
4. The calibration saves by itself 3 seconds after the 4th target. Press `r` to start again, or `Esc` to cancel.

What you see while calibrating:

- The target to do next pulses in yellow. A green ring fills around it while you hold a pinch.
- A beep and a green tick confirm each recorded target.
- The line under the title shows the hand state: `Hand: not seen`, `Hand: seen   pinch 0.52`, `Hold still... 60%`, or `Recorded. Open your hand.`

Pinching on the targets is the better way when your hand is detected at the screen: the calibration is then made where your hand really is. If the page says `Hand: not seen` when you stand at the screen, use the mouse.

The result is saved to `calibration.json`. It is reused as long as the camera, its resolution and the screen stay the same. Calibrate again whenever the camera or the screen moves.

## Cursor

After calibration, the mouse pointer follows the midpoint between your thumb tip and index tip while your hand is over the screen. When no hand is over the screen, the pointer is left alone, so you can use the trackpad as usual.

The hand is only searched for inside the screen area plus a margin (the grey rectangle in the preview). This makes a distant hand larger for the model and ignores people elsewhere in the picture. Only one hand is tracked.

You can minimize the preview window. Tracking goes on, and the display is kept awake while the program runs.

## Click and drag

| Gesture | Result |
| --- | --- |
| Quick pinch (touch thumb and index, then release) | Click |
| Two quick pinches at the same place | Double click (macOS only for now) |
| Pinch and hold, move, then release | Drag: move a window, select text, move a slider |

How it works:

- When a pinch starts, the mouse button goes down at the place the cursor was just before your fingers began to close. The cursor then stays still for a short time (250 ms), so the click does not slip.
- If you release within that time, it is a click. If you keep pinching, the cursor moves again with the button held down, which is a drag.
- If your hand disappears during a drag, the button is released after a few frames. It is also released when you pause, recalibrate or quit.

To change the freeze time, quit the program and edit `freeze_ms` in `settings.json`.

To take back control at any time: move your hand out of the screen area and use the trackpad, press `space` in the preview window to pause, or press `Ctrl+C` in the terminal.

## Permissions

The program detects your OS at startup and prints what to enable.

**macOS**

- Camera: System Settings > Privacy & Security > Camera. Turn on the app you launch from (Terminal, iTerm or Visual Studio Code). The first run shows a prompt: click Allow, then run again.
- Accessibility (to move and click the mouse): System Settings > Privacy & Security > Accessibility. Turn on the same app, then restart it. Until then the preview shows `MOUSE BLOCKED`.

**Windows**

- Camera: Settings > Privacy & security > Camera. Turn on "Camera access" and "Let desktop apps access your camera".
- Mouse control needs no permission.

**Linux**

- Camera: your user must be in the `video` group.
- Mouse control works on X11. Wayland blocks simulated mouse input.

## Debug preview

- Top left: state (`OPEN`, `PINCHED`, `NO HAND`, `PAUSED`), the live pinch value, the current thresholds, and the mouse status (`CURSOR ON`, `BUTTON DOWN`, `DRAGGING`, `NOT CALIBRATED`, `MOUSE BLOCKED`).
- Yellow outline: the calibrated screen. Grey rectangle: the area searched for the hand.
- Top right: FPS.
- Bottom left: the pinch value over the last few seconds, with the two threshold lines.
- On the hand: all 21 landmarks. The thumb tip and index tip are highlighted. The yellow ring is the midpoint the cursor will follow.

Sliders (at the top of the window):

| Slider | Meaning |
| --- | --- |
| `close x100` | The hand becomes pinched when the value stays below this. 25 means 0.25. |
| `open x100` | The hand becomes open when the value stays above this. Always kept above `close`. |
| `frames` | How many frames in a row are needed before the state changes. |
| `smoothing` | Cursor smoothing, from 1 (fast, shaky) to 10 (steady, slower). |

Slider values are saved to `settings.json` when you quit.

Hotkeys (click the preview window first):

| Key | Action |
| --- | --- |
| `space` or `p` | Pause or resume (the mouse is left alone while paused) |
| `r` | Calibrate again |
| `q` or `Esc` | Quit |

## How the pinch value works

Pinch value = distance from thumb tip to index tip, divided by hand size.

Hand size is the longest side of the palm triangle (wrist, index knuckle, pinky knuckle). Dividing by it makes the value the same for a near hand and a far hand.

Two thresholds prevent flicker: the value must go below `close` to pinch and above `open` to release. Values in between keep the current state.

## Tests

```bash
uv run pytest
```
