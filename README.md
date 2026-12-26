# screen touch

Control a projected screen with a finger pinch, using the laptop webcam.

Built with OpenCV and the MediaPipe Tasks hand landmarker.

## Status

| Phase | What it does | State |
| --- | --- | --- |
| 1 | Hand tracking and the live pinch value. No mouse control. | Done |
| 2 | Calibration (4 corners, homography) and cursor movement. | Not started |
| 3 | Click and drag. | Not started |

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

Options:

| Option | Meaning |
| --- | --- |
| `--camera 1` | Use this camera index and skip the question. |
| `--width 1280 --height 720` | Requested camera resolution. |
| `--no-window` | Print the values in the terminal instead of showing the preview. |

## Permissions

The program detects your OS at startup and prints what to enable.

**macOS**

- Camera: System Settings > Privacy & Security > Camera. Turn on the app you launch from (Terminal, iTerm or Visual Studio Code). The first run shows a prompt: click Allow, then run again.
- Accessibility (from Phase 2, to move the mouse): System Settings > Privacy & Security > Accessibility. Turn on the same app, then restart it.

**Windows**

- Camera: Settings > Privacy & security > Camera. Turn on "Camera access" and "Let desktop apps access your camera".
- Mouse control needs no permission.

**Linux**

- Camera: your user must be in the `video` group.
- Mouse control works on X11. Wayland blocks simulated mouse input.

## Debug preview

- Top left: state (`OPEN`, `PINCHED`, `NO HAND`, `PAUSED`), the live pinch value, and the current thresholds.
- Top right: FPS.
- Bottom left: the pinch value over the last few seconds, with the two threshold lines.
- On the hand: all 21 landmarks. The thumb tip and index tip are highlighted. The yellow ring is the midpoint the cursor will follow.

Sliders (at the top of the window):

| Slider | Meaning |
| --- | --- |
| `close x100` | The hand becomes pinched when the value stays below this. 25 means 0.25. |
| `open x100` | The hand becomes open when the value stays above this. Always kept above `close`. |
| `frames` | How many frames in a row are needed before the state changes. |

Slider values are saved to `settings.json` when you quit.

Hotkeys (click the preview window first):

| Key | Action |
| --- | --- |
| `space` or `p` | Pause or resume tracking |
| `q` or `Esc` | Quit |

## How the pinch value works

Pinch value = distance from thumb tip to index tip, divided by hand size.

Hand size is the longest side of the palm triangle (wrist, index knuckle, pinky knuckle). Dividing by it makes the value the same for a near hand and a far hand.

Two thresholds prevent flicker: the value must go below `close` to pinch and above `open` to release. Values in between keep the current state.

## Tests

```bash
uv run pytest
```
