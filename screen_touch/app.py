"""Phase 1: hand tracking and the live pinch value. No mouse control yet."""

from __future__ import annotations

import argparse
import time
from collections import deque

import cv2

from . import debug_view, permissions
from .cameras import pick_camera
from .pinch import PinchDetector, pinch_ratio
from .settings import Settings
from .tracker import HandTracker

KEY_QUIT = (ord("q"), 27)  # q or Esc
KEY_PAUSE = (ord(" "), ord("p"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="screen_touch",
        description="Control a projected screen with a finger pinch (Phase 1: tracking only).",
    )
    parser.add_argument("--camera", type=int, default=None, help="camera index (skips the camera question)")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--no-window", action="store_true", help="print values instead of showing the preview")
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


def main() -> int:
    args = parse_args()
    print(permissions.report())
    print()

    settings = Settings.load()
    camera_index, camera_name = pick_camera(args.camera, settings.camera)
    print(f"Using camera {camera_index}: {camera_name}")
    cap = open_camera(camera_index, args.width, args.height)
    if cap is None:
        print(permissions.camera_help())
        return 1
    if args.camera is None:
        settings.camera = camera_name
        settings.save()

    tracker = HandTracker()
    detector = PinchDetector(settings)
    window = None if args.no_window else debug_view.DebugWindow(settings)
    history: deque[float | None] = deque(maxlen=180)

    paused = False
    fps = 0.0
    frames = 0
    failed_reads = 0
    last_time = time.perf_counter()
    last_print = last_time
    print("Running. Keys in the preview window: space = pause, q = quit.")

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

            pts = None
            ratio = None
            if paused:
                detector.reset()
            else:
                pts = tracker.detect(frame)
                ratio = pinch_ratio(pts) if pts is not None else None
                detector.update(ratio)
            history.append(ratio)

            now = time.perf_counter()
            dt = now - last_time
            last_time = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0.0 else 0.9 * fps + 0.1 / dt

            if window is not None:
                window.read_sliders(settings)
                debug_view.draw(frame, pts, ratio, detector.pinched, paused, fps, settings, history)
                key = window.show(frame)
                if key in KEY_QUIT or window.closed():
                    break
                if key in KEY_PAUSE:
                    paused = not paused
            elif now - last_print >= 0.5:
                last_print = now
                state = "NO HAND" if pts is None else ("PINCHED" if detector.pinched else "OPEN")
                value = "--" if ratio is None else f"{ratio:.2f}"
                print(f"{fps:5.1f} FPS  pinch {value}  {state}")

            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        if window is not None:
            settings.save()
    return 0
