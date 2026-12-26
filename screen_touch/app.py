"""Hand tracking, calibration, cursor movement, click and drag."""

from __future__ import annotations

import argparse
import platform
import sys
import time
from collections import deque

import cv2

from . import debug_view, permissions
from .calibration import Calibration, run_calibration
from .cameras import pick_camera
from .cursor import OneEuroFilter, make_mouse
from .gestures import ClickDrag
from .pinch import PinchDetector, pinch_point, pinch_ratio
from .prompts import ask_yes_no
from .screens import Screen, pick_screen
from .settings import Settings
from .tracker import HandTracker

IS_MAC = platform.system() == "Darwin"

KEY_QUIT = (ord("q"), 27)  # q or Esc
KEY_PAUSE = (ord(" "), ord("p"))
KEY_RECALIBRATE = (ord("r"),)

CALIBRATION_HELP = """
Calibration:
  1. A page with 4 round targets fills the screen, with the camera picture in the middle.
  2. Point the camera so it sees all 4 targets.
  3. For each target in order (1, 2, 3, 4), do one of these:
       - go to the screen, pinch on the target and hold until you hear a beep, or
       - click the target in the camera picture with the mouse.
  4. It saves by itself 3 seconds after the 4th target.
     Press r to start again, Esc to cancel.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="screen_touch",
        description="Control a projected screen with a finger pinch.",
    )
    parser.add_argument("--camera", type=int, default=None, help="camera index (skips the camera question)")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--no-window", action="store_true", help="print values instead of showing the preview")
    parser.add_argument("--no-mouse", action="store_true", help="track only, never move the mouse")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (for testing)")
    return parser.parse_args()


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # The first frames can fail while the camera starts up.
    for _ in range(30):
        ok, _frame = cap.read()
        if ok:
            return cap
        time.sleep(0.05)
    cap.release()
    return None


def setup_calibration(
    cap: cv2.VideoCapture,
    camera: str,
    frame_size: tuple[int, int],
    screen: Screen,
    interactive: bool,
    tracker: HandTracker,
    settings: Settings,
) -> Calibration | None:
    """Loads the saved calibration or asks to make a new one."""
    saved = Calibration.load()
    if saved is not None and not saved.matches(camera, frame_size, screen):
        saved = None

    if not interactive:
        return saved
    if saved is not None:
        question, default = "A calibration is saved for this camera and screen. Calibrate again?", False
    else:
        question, default = "The screen is not calibrated yet. Calibrate now?", True
    if not ask_yes_no(question, default):
        return saved

    print(CALIBRATION_HELP)
    return run_calibration(cap, camera, screen, tracker, settings) or saved


def mouse_allowed() -> bool:
    """False when the OS blocks this program from moving the mouse."""
    return permissions.mac_accessibility_granted() is not False


def main() -> int:
    args = parse_args()
    print(permissions.report())
    print()

    settings = Settings.load()
    interactive = sys.stdin.isatty()

    camera_index, camera_name = pick_camera(args.camera, settings.camera)
    print(f"Using camera {camera_index}: {camera_name}")
    cap = open_camera(camera_index, args.width, args.height)
    if cap is None:
        print(permissions.camera_help())
        return 1
    if args.camera is None:
        settings.camera = camera_name
    ok, frame = cap.read()
    if not ok:
        print(permissions.camera_help())
        return 1
    frame_size = (frame.shape[1], frame.shape[0])

    if IS_MAC:
        from . import macos

        macos.keep_awake()

    tracker = HandTracker()
    screen = pick_screen(settings.screen)
    calibration = None
    if screen is not None:
        print(f"Using screen: {screen.label()}")
        settings.screen = screen.name
        calibration = setup_calibration(
            cap, camera_name, frame_size, screen, interactive, tracker, settings
        )
    settings.save()

    mouse = None if args.no_mouse else make_mouse()
    mouse_ok = mouse is not None and mouse_allowed()
    if mouse is not None and calibration is not None and not mouse_ok and IS_MAC:
        macos.request_accessibility()  # shows the system prompt
        print("\nThe mouse is blocked until you allow Accessibility (see above), then restart.\n")

    detector = PinchDetector(settings)
    smoother = OneEuroFilter()
    gesture = ClickDrag(mouse, settings) if mouse is not None else None
    window = None if args.no_window else debug_view.DebugWindow(settings)
    history: deque[float | None] = deque(maxlen=180)

    paused = False
    fps = 0.0
    frames = 0
    failed_reads = 0
    last_time = time.perf_counter()
    last_print = last_time
    print("Running. Keys in the preview window: space = pause, r = recalibrate, q = quit.")
    print("You can minimize the preview window. Tracking goes on.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failed_reads += 1
                if failed_reads > 60:
                    print("The camera stopped sending frames.")
                    return 1
                continue
            failed_reads = 0
            now = time.perf_counter()

            pts = None
            ratio = None
            if paused:
                event = detector.reset()
            else:
                crop = calibration.crop() if calibration is not None else None
                pts = tracker.detect(frame, crop)
                ratio = pinch_ratio(pts) if pts is not None else None
                event = detector.update(ratio)
            history.append(ratio)

            # Cursor: the smoothed pinch point, while it is over the screen.
            cursor = None
            if calibration is not None and pts is not None:
                target = calibration.clamp(*calibration.to_screen(pinch_point(pts)))
                if target is not None:
                    smoother.min_cutoff = 2.0 / settings.smoothing
                    x, y = smoother(target, now)
                    cursor = (float(x), float(y))
            if cursor is None:
                smoother.reset()

            # Mouse: move, click and drag.
            if gesture is not None:
                if mouse_ok:
                    gesture.update(cursor, event, now)
                else:
                    gesture.cancel()

            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 / dt
            if frames % 60 == 59 and mouse is not None:
                mouse_ok = mouse_allowed()

            if paused:
                status, status_ok = "MOUSE OFF (paused)", False
            elif calibration is None:
                status, status_ok = "NOT CALIBRATED - press r", False
            elif mouse is None:
                status, status_ok = "MOUSE OFF (--no-mouse)", False
            elif not mouse_ok:
                status, status_ok = "MOUSE BLOCKED - allow Accessibility", False
            elif gesture.state == "pressed":
                status, status_ok = "BUTTON DOWN (click or drag)", True
            elif gesture.state == "dragging":
                status, status_ok = "DRAGGING", True
            else:
                status, status_ok = "CURSOR ON", True

            if window is not None:
                window.read_sliders(settings)
                debug_view.draw(
                    frame, pts, ratio, detector.pinched, paused, fps, settings, history,
                    calibration, status, status_ok,
                )
                key = window.show(frame)
                if key in KEY_QUIT or window.closed():
                    break
                if key in KEY_PAUSE:
                    paused = not paused
                if key in KEY_RECALIBRATE and screen is not None:
                    if gesture is not None:
                        gesture.cancel()
                    detector.reset()
                    calibration = run_calibration(cap, camera_name, screen, tracker, settings) or calibration
                    smoother.reset()
                    last_time = time.perf_counter()
            elif now - last_print >= 0.5:
                last_print = now
                state = "NO HAND" if pts is None else ("PINCHED" if detector.pinched else "OPEN")
                value = "--" if ratio is None else f"{ratio:.2f}"
                print(f"{fps:5.1f} FPS  pinch {value}  {state}  {status}")

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if gesture is not None:
            gesture.cancel()  # never leave the button held down
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        if window is not None:
            settings.save()
    return 0
