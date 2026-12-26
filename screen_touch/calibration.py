"""Screen calibration: 4 clicked corners -> homography from camera to screen."""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .hand_drawing import draw_hand
from .pinch import PinchDetector, pinch_point, pinch_ratio
from .screens import Screen
from .settings import ROOT, Settings
from .tracker import HandTracker

CALIBRATION_PATH = ROOT / "calibration.json"
WINDOW = "screen touch - calibration"
IS_MAC = platform.system() == "Darwin"

# Hand detection runs on the screen area plus this much around it (as a share
# of the area's longer side), so a hand at the screen edge is still whole.
CROP_MARGIN = 0.25

# A point this far outside the screen (as a share of its size) still counts
# and is moved to the edge. Further out, the cursor is left alone.
EDGE_TOLERANCE = 0.05

# A pinch must be held on a target this long to record it.
HOLD_SECONDS = 0.8

# After the 4th point, the calibration is saved after this delay.
SAVE_DELAY_SECONDS = 3.0

# The magnifier under the mouse pointer stays this long after the mouse stops.
MAGNIFIER_SECONDS = 3.0

TARGET_NAMES = ["top left", "top right", "bottom right", "bottom left"]

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (120, 120, 120)
GREEN = (90, 200, 90)
YELLOW = (60, 220, 250)
RED = (70, 70, 235)

KEY_ENTER = (13, 10)
KEY_ESC = 27


@dataclass
class Calibration:
    camera: str
    frame_size: tuple[int, int]  # camera frame (width, height)
    screen: Screen
    camera_points: list[tuple[float, float]]  # the 4 targets as the camera sees them
    screen_points: list[tuple[float, float]]  # the same 4 targets in mouse coordinates

    def __post_init__(self):
        self.homography = cv2.getPerspectiveTransform(
            np.array(self.camera_points, dtype=np.float32),
            np.array(self.screen_points, dtype=np.float32),
        )

    def matches(self, camera: str, frame_size: tuple[int, int], screen: Screen) -> bool:
        """True when this calibration was made with the same camera and screen."""
        return (
            self.camera == camera
            and tuple(self.frame_size) == tuple(frame_size)
            and self.screen == screen
        )

    def to_screen(self, point) -> tuple[float, float]:
        """Maps a camera pixel to mouse coordinates."""
        x, y, w = self.homography @ np.array([point[0], point[1], 1.0])
        if abs(w) < 1e-9:
            return float("inf"), float("inf")
        return float(x / w), float(y / w)

    def clamp(self, x: float, y: float) -> tuple[float, float] | None:
        """The point moved onto the screen, or None when it is too far outside."""
        s = self.screen
        tx, ty = s.width * EDGE_TOLERANCE, s.height * EDGE_TOLERANCE
        if not (s.x - tx <= x <= s.x + s.width + tx and s.y - ty <= y <= s.y + s.height + ty):
            return None
        return (
            min(max(x, s.x), s.x + s.width - 1),
            min(max(y, s.y), s.y + s.height - 1),
        )

    def crop(self) -> tuple[int, int, int, int]:
        """Camera region to search for the hand: (x0, y0, x1, y1)."""
        pts = np.array(self.camera_points)
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        margin = CROP_MARGIN * max(x1 - x0, y1 - y0)
        w, h = self.frame_size
        return (
            int(max(x0 - margin, 0)),
            int(max(y0 - margin, 0)),
            int(min(x1 + margin, w)),
            int(min(y1 + margin, h)),
        )

    def save(self, path: Path = CALIBRATION_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path = CALIBRATION_PATH) -> "Calibration | None":
        try:
            data = json.loads(path.read_text())
            return cls(
                camera=str(data["camera"]),
                frame_size=(int(data["frame_size"][0]), int(data["frame_size"][1])),
                screen=Screen(**data["screen"]),
                camera_points=[(float(x), float(y)) for x, y in data["camera_points"]],
                screen_points=[(float(x), float(y)) for x, y in data["screen_points"]],
            )
        except (OSError, ValueError, KeyError, TypeError, IndexError, cv2.error):
            return None


def is_valid_quad(points: list[tuple[float, float]]) -> bool:
    """The 4 points must form a convex shape of a usable size."""
    quad = np.array(points, dtype=np.float32)
    return bool(cv2.isContourConvex(quad)) and cv2.contourArea(quad) > 2500


class PinchHold:
    """Reports a point once a pinch has been held still on it for a moment.

    After a report, the hand must open before the next pinch counts.
    """

    def __init__(self, hold_seconds: float = HOLD_SECONDS, max_move: float = 25.0):
        self.hold_seconds = hold_seconds
        self.max_move = max_move  # camera pixels the pinch may drift while held
        self.armed = True
        self.progress = 0.0
        self._start = 0.0
        self._samples: list = []

    def reset(self) -> None:
        self.progress = 0.0
        self._samples = []

    def update(self, point, pinched: bool, now: float):
        """Feed one frame. Returns the held point (camera pixels) once, else None."""
        if not pinched:
            self.armed = True
        if not pinched or point is None or not self.armed:
            self.reset()
            return None
        if not self._samples or np.linalg.norm(np.subtract(point, self._samples[0])) > self.max_move:
            self._start = now  # new pinch, or the hand moved: start counting again
            self._samples = [point]
        else:
            self._samples.append(point)
        self.progress = min((now - self._start) / self.hold_seconds, 1.0)
        if self.progress < 1.0:
            return None
        held = np.median(np.array(self._samples), axis=0)
        self.armed = False
        self.reset()
        return float(held[0]), float(held[1])


def _text(canvas, text, org, scale, colour, thickness=2):
    cv2.putText(canvas, text, org, FONT, scale, colour, thickness, cv2.LINE_AA)


def _centred_text(canvas, text, cx, y, scale, colour, thickness=2):
    (tw, _th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    _text(canvas, text, (int(cx - tw / 2), int(y)), scale, colour, thickness)


class _Layout:
    """Where things go on the calibration page."""

    def __init__(self, screen: Screen, frame_w: int, frame_h: int):
        # The page keeps the screen's shape. It is drawn at most 1920 wide and
        # stretched by the window to fill the screen.
        self.w = min(screen.width, 1920)
        self.h = round(self.w * screen.height / screen.width)
        self.k = self.h / 1080.0

        m = round(0.07 * min(self.w, self.h))
        self.radius = round(0.04 * min(self.w, self.h))
        self.targets = [(m, m), (self.w - m, m), (self.w - m, self.h - m), (m, self.h - m)]

        # Camera picture in the middle.
        scale = min(self.w * 0.62 / frame_w, self.h * 0.62 / frame_h)
        self.ew, self.eh = round(frame_w * scale), round(frame_h * scale)
        self.ex = (self.w - self.ew) // 2
        self.ey = (self.h - self.eh) // 2 + round(0.05 * self.h)
        self.frame_w, self.frame_h = frame_w, frame_h

    def to_camera(self, x: int, y: int) -> tuple[float, float] | None:
        """A point on the page -> camera pixel, or None outside the picture."""
        if not (self.ex <= x < self.ex + self.ew and self.ey <= y < self.ey + self.eh):
            return None
        return (
            (x - self.ex) * self.frame_w / self.ew,
            (y - self.ey) * self.frame_h / self.eh,
        )

    def to_page(self, point) -> tuple[int, int]:
        """A camera pixel -> position on the page."""
        return (
            round(self.ex + point[0] * self.ew / self.frame_w),
            round(self.ey + point[1] * self.eh / self.frame_h),
        )


@dataclass
class _View:
    """Everything the calibration page shows for one frame."""

    clicked: list  # camera points recorded so far
    headline: str
    headline_colour: tuple
    status: str
    status_colour: tuple
    pts: np.ndarray | None = None  # hand landmarks, camera pixels
    pinched: bool = False
    progress: float = 0.0  # how far the pinch hold is, 0..1
    mouse: tuple[int, int] | None = None  # pointer position on the page
    now: float = 0.0
    flash_until: float = 0.0  # the last recorded target flashes until then


def _draw_targets(page: np.ndarray, L: _Layout, view: _View) -> None:
    k = L.k
    n = len(view.clicked)
    for i, (tx, ty) in enumerate(L.targets):
        done, active = i < n, i == n
        ring = GREEN if done else (YELLOW if active else GREY)
        radius = L.radius
        if active:
            # The target to do next breathes, and fills up while a pinch is held.
            pulse = 0.5 + 0.5 * math.sin(view.now * 5.0)
            cv2.circle(page, (tx, ty), round(radius * (1.25 + 0.2 * pulse)), YELLOW, max(1, round(2 * k)), cv2.LINE_AA)
            if view.progress > 0:
                cv2.ellipse(
                    page, (tx, ty), (round(radius * 1.55), round(radius * 1.55)), -90, 0,
                    360 * view.progress, GREEN, max(4, round(12 * k)), cv2.LINE_AA,
                )
        if done and i == n - 1 and view.now < view.flash_until:
            radius = round(radius * 1.35)  # just recorded
        cv2.circle(page, (tx, ty), radius, WHITE, -1, cv2.LINE_AA)
        cv2.circle(page, (tx, ty), radius, ring, max(3, round(8 * k)), cv2.LINE_AA)
        arm = round(radius * 0.6)
        if done:
            tick = np.array([(tx - arm, ty), (tx - arm // 3, ty + arm * 2 // 3), (tx + arm, ty - arm * 2 // 3)], np.int32)
            cv2.polylines(page, [tick], False, GREEN, max(3, round(7 * k)), cv2.LINE_AA)
        else:
            cv2.line(page, (tx - arm, ty), (tx + arm, ty), BLACK, max(1, round(2 * k)), cv2.LINE_AA)
            cv2.line(page, (tx, ty - arm), (tx, ty + arm), BLACK, max(1, round(2 * k)), cv2.LINE_AA)
        # Number beside the target, towards the middle of the screen.
        side = 1 if tx < L.w / 2 else -1
        label_x = tx + side * round(L.radius * 2.1) - (0 if side > 0 else round(30 * k))
        _text(page, str(i + 1), (label_x, ty + round(16 * k)), 1.6 * k, ring, max(2, round(4 * k)))


def _draw_magnifier(page: np.ndarray, L: _Layout, frame: np.ndarray, mouse: tuple[int, int]) -> None:
    """A zoomed view of the camera picture under the pointer, for precise clicks."""
    point = L.to_camera(*mouse)
    if point is None:
        return
    half, size = 24, round(230 * L.k)  # camera pixels around the pointer, size on the page
    padded = cv2.copyMakeBorder(frame, half, half, half, half, cv2.BORDER_CONSTANT, value=BLACK)
    cx, cy = int(point[0]) + half, int(point[1]) + half
    zoom = cv2.resize(padded[cy - half:cy + half, cx - half:cx + half], (size, size), interpolation=cv2.INTER_NEAREST)
    mid = size // 2
    cv2.line(zoom, (mid, 0), (mid, size), YELLOW, 1)
    cv2.line(zoom, (0, mid), (size, mid), YELLOW, 1)
    cv2.rectangle(zoom, (0, 0), (size - 1, size - 1), YELLOW, 2)
    # Beside the pointer, on whichever side has room.
    gap = round(30 * L.k)
    x = mouse[0] + gap if mouse[0] + gap + size < L.w else mouse[0] - gap - size
    y = min(max(mouse[1] - size // 2, 0), L.h - size)
    page[y:y + size, x:x + size] = zoom


def _draw_page(layout: _Layout, frame: np.ndarray, view: _View) -> np.ndarray:
    L = layout
    k = L.k
    page = np.zeros((L.h, L.w, 3), np.uint8)
    _draw_targets(page, L, view)

    # Camera picture with the hand and the points recorded so far.
    picture = frame.copy()
    if view.pts is not None:
        draw_hand(picture, view.pts, view.pinched, L.frame_h / 720.0)
    page[L.ey:L.ey + L.eh, L.ex:L.ex + L.ew] = cv2.resize(picture, (L.ew, L.eh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(page, (L.ex - 1, L.ey - 1), (L.ex + L.ew, L.ey + L.eh), GREY, 1)

    if view.pts is not None and view.progress > 0:
        centre = L.to_page(pinch_point(view.pts))
        cv2.ellipse(page, centre, (round(26 * k), round(26 * k)), -90, 0, 360 * view.progress, GREEN, max(3, round(6 * k)), cv2.LINE_AA)

    page_points = [L.to_page(p) for p in view.clicked]
    if len(page_points) == 4:
        cv2.polylines(page, [np.array(page_points, np.int32)], True, GREEN, max(2, round(2 * k)), cv2.LINE_AA)
    for i, p in enumerate(page_points):
        cv2.circle(page, p, max(4, round(7 * k)), GREEN, -1, cv2.LINE_AA)
        _text(page, str(i + 1), (p[0] + round(10 * k), p[1] - round(10 * k)), 0.8 * k, GREEN)

    if view.mouse is not None and len(view.clicked) < 4:
        _draw_magnifier(page, L, frame, view.mouse)

    # Text above the picture.
    cx = L.w / 2
    _centred_text(page, view.headline, cx, L.ey - round(88 * k), 1.0 * k, view.headline_colour, max(2, round(2 * k)))
    _centred_text(page, view.status, cx, L.ey - round(50 * k), 0.8 * k, view.status_colour, max(1, round(2 * k)))
    _centred_text(
        page,
        "The camera must see all 4 round targets in the corners of this screen.   r: start again   Esc: cancel",
        cx, L.ey - round(16 * k), 0.6 * k, WHITE, 1,
    )
    return page


def _screen_points(layout: _Layout, screen: Screen) -> list[tuple[float, float]]:
    """Where the 4 targets are on the real screen, in mouse coordinates."""
    rect = None
    if IS_MAC:
        from . import macos

        rect = macos.content_rect(WINDOW)
    if rect is None:
        rect = (screen.x, screen.y, screen.width, screen.height)
    x, y, w, h = rect
    return [(x + tx * w / layout.w, y + ty * h / layout.h) for tx, ty in layout.targets]


def _beep() -> None:
    """A short sound, so you know a target was recorded without looking."""
    if IS_MAC:
        from AppKit import NSBeep

        NSBeep()
    else:
        print("\a", end="", flush=True)


def _pump(seconds: float) -> None:
    """Lets the window system finish an animation."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        cv2.waitKey(10)


def run_calibration(
    cap: cv2.VideoCapture,
    camera: str,
    screen: Screen,
    tracker: HandTracker,
    settings: Settings,
) -> Calibration | None:
    """Shows the calibration page on `screen`. Returns None when cancelled.

    Each target is recorded either by pinching on it and holding, or by
    clicking it in the camera picture.
    """
    ok, frame = cap.read()
    if not ok:
        return None
    frame_h, frame_w = frame.shape[:2]
    layout = _Layout(screen, frame_w, frame_h)
    detector = PinchDetector(settings)
    hold = PinchHold(max_move=0.02 * frame_w)

    clicked: list[tuple[float, float]] = []
    mouse: list = [None, 0.0]  # pointer position on the page, and when it last moved
    flash_until = [0.0]

    def record(point: tuple[float, float]) -> None:
        if len(clicked) < 4:
            clicked.append(point)
            flash_until[0] = time.monotonic() + 0.5
            _beep()

    def on_mouse(event, x, y, _flags, _param):
        mouse[:] = [(x, y), time.monotonic()]
        if event == cv2.EVENT_LBUTTONDOWN:
            point = layout.to_camera(x, y)
            if point is not None:
                record(point)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW, np.zeros((layout.h, layout.w, 3), np.uint8))
    cv2.waitKey(1)
    # Put the window on the chosen screen before it goes fullscreen.
    if IS_MAC:
        from . import macos

        macos.place_window(
            WINDOW, screen.x + screen.width * 0.1, screen.y + screen.height * 0.1,
            screen.width * 0.8, screen.height * 0.8,
        )
        macos.activate()
    else:
        cv2.moveWindow(WINDOW, screen.x, screen.y)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW, on_mouse)

    def finish() -> Calibration:
        return Calibration(
            camera=camera,
            frame_size=(frame_w, frame_h),
            screen=screen,
            camera_points=list(clicked),
            screen_points=_screen_points(layout, screen),
        )

    result = None
    done_at = None  # when the 4th point was recorded
    try:
        while True:
            ok, new_frame = cap.read()
            if ok:
                frame = new_frame
            now = time.monotonic()

            pts = tracker.detect(frame)
            ratio = pinch_ratio(pts) if pts is not None else None
            detector.update(ratio)
            held = hold.update(pinch_point(pts) if pts is not None else None, detector.pinched, now)
            if held is not None:
                record(held)

            n = len(clicked)
            if n < 4:
                done_at = None
                headline = f"Target {n + 1} ({TARGET_NAMES[n]}): pinch on it and hold, or click it in the camera picture"
                headline_colour = YELLOW
            else:
                done_at = done_at or now
                left = SAVE_DELAY_SECONDS - (now - done_at)
                valid = is_valid_quad(clicked)
                if left <= 0:
                    if valid:
                        result = finish()
                        break
                    clicked.clear()
                    continue
                if valid:
                    headline, headline_colour = f"Done. Saving in {math.ceil(left)}...   (r: start again)", GREEN
                else:
                    headline = f"These 4 points do not form a screen shape. Starting again in {math.ceil(left)}..."
                    headline_colour = RED

            if pts is None:
                status, status_colour = "Hand: not seen", GREY
            elif hold.progress > 0:
                status, status_colour = f"Hold still... {round(hold.progress * 100)}%", GREEN
            elif detector.pinched and not hold.armed:
                status, status_colour = "Recorded. Open your hand.", GREEN
            else:
                status, status_colour = f"Hand: seen   pinch {ratio:.2f}", WHITE

            view = _View(
                clicked, headline, headline_colour, status, status_colour,
                pts, detector.pinched, hold.progress if n < 4 else 0.0,
                # The magnifier hides when the mouse has not moved for a while.
                mouse[0] if now - mouse[1] < MAGNIFIER_SECONDS else None,
                now, flash_until[0],
            )
            cv2.imshow(WINDOW, _draw_page(layout, frame, view))
            key = cv2.waitKey(1) & 0xFF
            if key == KEY_ESC:
                break
            if key == ord("r"):
                clicked.clear()
            if key in KEY_ENTER and len(clicked) == 4 and is_valid_quad(clicked):
                result = finish()
                break
    finally:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        _pump(1.0)
        cv2.destroyWindow(WINDOW)
        _pump(0.3)

    if result is not None:
        result.save()
    return result
