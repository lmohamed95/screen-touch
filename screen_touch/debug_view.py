"""Debug preview window: landmarks, pinch value, state, FPS and sliders."""

from __future__ import annotations

import platform
from collections.abc import Sequence

import cv2
import numpy as np

from .calibration import Calibration
from .pinch import INDEX_TIP, THUMB_TIP, pinch_point
from .settings import Settings
from .tracker import HAND_CONNECTIONS

WINDOW = "screen touch - debug"

# Sliders hold integers, so thresholds are shown multiplied by 100.
SLIDER_CLOSE = "close x100"
SLIDER_OPEN = "open x100"
SLIDER_FRAMES = "frames"
SLIDER_SMOOTHING = "smoothing"

# BGR colours.
GREEN = (90, 200, 90)
RED = (70, 70, 235)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)
YELLOW = (60, 220, 250)
DARK = (25, 25, 25)

FONT = cv2.FONT_HERSHEY_SIMPLEX
GRAPH_MAX = 1.2  # top of the pinch graph


def _panel(frame: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Darken a rectangle so text on top stays readable."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    region = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = cv2.addWeighted(region, 0.35, np.full_like(region, DARK), 0.65, 0)


def draw(
    frame: np.ndarray,
    pts: np.ndarray | None,
    ratio: float | None,
    pinched: bool,
    paused: bool,
    fps: float,
    settings: Settings,
    history: Sequence[float | None],
    calibration: Calibration | None = None,
    status: str = "",
    status_ok: bool = True,
) -> np.ndarray:
    """Draws the debug overlay onto `frame` (in place) and returns it."""
    h, w = frame.shape[:2]
    k = h / 720.0  # scale everything with the frame size
    colour = RED if pinched else GREEN

    if calibration is not None:
        # The calibrated screen (yellow) and the area searched for the hand (grey).
        quad = np.array(calibration.camera_points, np.int32)
        cv2.polylines(frame, [quad], True, YELLOW, max(1, round(2 * k)), cv2.LINE_AA)
        x0, y0, x1, y1 = calibration.crop()
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), GREY, max(1, round(1 * k)))

    if pts is not None:
        p = pts.astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(p[a]), tuple(p[b]), GREY, max(1, round(2 * k)), cv2.LINE_AA)
        for x, y in p:
            cv2.circle(frame, (int(x), int(y)), max(2, round(4 * k)), WHITE, -1, cv2.LINE_AA)
        # The pinch itself: thumb tip, index tip, and the point the cursor will follow.
        cv2.line(frame, tuple(p[THUMB_TIP]), tuple(p[INDEX_TIP]), colour, max(2, round(3 * k)), cv2.LINE_AA)
        for i in (THUMB_TIP, INDEX_TIP):
            cv2.circle(frame, tuple(p[i]), round(8 * k), colour, -1, cv2.LINE_AA)
        mid = tuple(pinch_point(pts).astype(int))
        cv2.circle(frame, mid, round(10 * k), YELLOW, max(2, round(2 * k)), cv2.LINE_AA)

    # Status panel, top left.
    if paused:
        state, state_colour = "PAUSED", YELLOW
    elif pts is None:
        state, state_colour = "NO HAND", GREY
    else:
        state, state_colour = ("PINCHED", RED) if pinched else ("OPEN", GREEN)

    value = "--" if ratio is None else f"{ratio:.2f}"
    _panel(frame, 0, 0, round(380 * k), round(176 * k))
    cv2.putText(frame, state, (round(14 * k), round(48 * k)), FONT, 1.3 * k, state_colour, max(2, round(3 * k)), cv2.LINE_AA)
    cv2.putText(frame, f"pinch {value}", (round(14 * k), round(92 * k)), FONT, 0.95 * k, WHITE, max(1, round(2 * k)), cv2.LINE_AA)
    cv2.putText(
        frame,
        f"close<{settings.close_thr:.2f}  open>{settings.open_thr:.2f}  x{settings.frames}",
        (round(14 * k), round(124 * k)), FONT, 0.55 * k, GREY, max(1, round(1 * k)), cv2.LINE_AA,
    )
    cv2.putText(
        frame, status, (round(14 * k), round(158 * k)), FONT, 0.6 * k,
        GREEN if status_ok else YELLOW, max(1, round(2 * k)), cv2.LINE_AA,
    )

    # FPS, top right.
    fps_text = f"{fps:.0f} FPS"
    (tw, _), _ = cv2.getTextSize(fps_text, FONT, 0.8 * k, max(1, round(2 * k)))
    _panel(frame, w - tw - round(28 * k), 0, w, round(44 * k))
    cv2.putText(frame, fps_text, (w - tw - round(14 * k), round(30 * k)), FONT, 0.8 * k, WHITE, max(1, round(2 * k)), cv2.LINE_AA)

    _draw_graph(frame, history, settings, k)

    # Hotkeys, bottom right.
    keys = "space: pause   r: recalibrate   q: quit"
    (tw, _), _ = cv2.getTextSize(keys, FONT, 0.55 * k, 1)
    _panel(frame, w - tw - round(28 * k), h - round(34 * k), w, h)
    cv2.putText(frame, keys, (w - tw - round(14 * k), h - round(12 * k)), FONT, 0.55 * k, WHITE, 1, cv2.LINE_AA)
    return frame


def _draw_graph(frame: np.ndarray, history: Sequence[float | None], settings: Settings, k: float) -> None:
    """Rolling plot of the pinch value with both thresholds, bottom left."""
    h, _ = frame.shape[:2]
    gw, gh, pad = round(420 * k), round(130 * k), round(12 * k)
    x0, y1 = pad, h - pad
    y0 = y1 - gh
    _panel(frame, x0, y0, x0 + gw, y1)

    def y_of(value: float) -> int:
        return int(y1 - min(max(value, 0.0), GRAPH_MAX) / GRAPH_MAX * gh)

    for thr, colour, label in (
        (settings.close_thr, RED, "close"),
        (settings.open_thr, GREEN, "open"),
    ):
        y = y_of(thr)
        cv2.line(frame, (x0, y), (x0 + gw, y), colour, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (x0 + gw - round(52 * k), y - round(4 * k)), FONT, 0.45 * k, colour, 1, cv2.LINE_AA)

    n = len(history)
    if n < 2:
        return
    step = gw / (history.maxlen - 1 if getattr(history, "maxlen", None) else n - 1)
    prev = None
    for i, value in enumerate(history):
        if value is None:
            prev = None  # gap while no hand is visible
            continue
        point = (int(x0 + i * step), y_of(value))
        if prev is not None:
            cv2.line(frame, prev, point, WHITE, max(1, round(2 * k)), cv2.LINE_AA)
        prev = point


class DebugWindow:
    """The preview window with its threshold sliders."""

    def __init__(self, settings: Settings):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 960, 540)
        nothing = lambda _value: None  # values are read every frame instead
        cv2.createTrackbar(SLIDER_CLOSE, WINDOW, round(settings.close_thr * 100), 100, nothing)
        cv2.createTrackbar(SLIDER_OPEN, WINDOW, round(settings.open_thr * 100), 100, nothing)
        cv2.createTrackbar(SLIDER_FRAMES, WINDOW, settings.frames, 10, nothing)
        cv2.setTrackbarMin(SLIDER_FRAMES, WINDOW, 1)
        cv2.createTrackbar(SLIDER_SMOOTHING, WINDOW, settings.smoothing, 10, nothing)
        cv2.setTrackbarMin(SLIDER_SMOOTHING, WINDOW, 1)

    def read_sliders(self, settings: Settings) -> None:
        """Copies slider values into `settings`, keeping open above close."""
        settings.close_thr = cv2.getTrackbarPos(SLIDER_CLOSE, WINDOW) / 100.0
        settings.open_thr = cv2.getTrackbarPos(SLIDER_OPEN, WINDOW) / 100.0
        settings.frames = cv2.getTrackbarPos(SLIDER_FRAMES, WINDOW)
        settings.smoothing = cv2.getTrackbarPos(SLIDER_SMOOTHING, WINDOW)
        settings.normalize()
        # Move the sliders if a value had to be corrected.
        for name, value in (
            (SLIDER_CLOSE, round(settings.close_thr * 100)),
            (SLIDER_OPEN, round(settings.open_thr * 100)),
        ):
            if cv2.getTrackbarPos(name, WINDOW) != value:
                cv2.setTrackbarPos(name, WINDOW, value)

    def show(self, frame: np.ndarray) -> int:
        """Shows the frame and returns the pressed key code (255 when none)."""
        cv2.imshow(WINDOW, frame)
        return cv2.waitKey(1) & 0xFF

    def closed(self) -> bool:
        """True when the user closed the window (minimizing does not count)."""
        if platform.system() == "Darwin":
            # macOS reports a minimized window as not visible, and tracking
            # must go on while it is minimized. Quit with q instead.
            return False
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True
