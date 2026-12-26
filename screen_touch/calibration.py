"""Screen calibration: 4 clicked corners -> homography from camera to screen."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .screens import Screen
from .settings import ROOT

CALIBRATION_PATH = ROOT / "calibration.json"
WINDOW = "screen touch - calibration"

# Hand detection runs on the screen area plus this much around it (as a share
# of the area's longer side), so a hand at the screen edge is still whole.
CROP_MARGIN = 0.25

# A point this far outside the screen (as a share of its size) still counts
# and is moved to the edge. Further out, the cursor is left alone.
EDGE_TOLERANCE = 0.05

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
    """The 4 clicked points must form a convex shape of a usable size."""
    quad = np.array(points, dtype=np.float32)
    return bool(cv2.isContourConvex(quad)) and cv2.contourArea(quad) > 2500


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
        self.ey = (self.h - self.eh) // 2 + round(0.04 * self.h)
        self.frame_w, self.frame_h = frame_w, frame_h

    def to_camera(self, x: int, y: int) -> tuple[float, float] | None:
        """A click on the page -> camera pixel, or None outside the picture."""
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


def _draw_page(layout: _Layout, frame: np.ndarray, clicked: list, message: str | None) -> np.ndarray:
    L = layout
    k = L.k
    page = np.zeros((L.h, L.w, 3), np.uint8)

    # Corner targets.
    for i, (tx, ty) in enumerate(L.targets):
        if i < len(clicked):
            ring = GREEN
        elif i == len(clicked):
            ring = YELLOW
        else:
            ring = GREY
        cv2.circle(page, (tx, ty), L.radius, WHITE, -1, cv2.LINE_AA)
        cv2.circle(page, (tx, ty), L.radius, ring, max(3, round(8 * k)), cv2.LINE_AA)
        arm = round(L.radius * 0.6)
        cv2.line(page, (tx - arm, ty), (tx + arm, ty), BLACK, max(1, round(2 * k)), cv2.LINE_AA)
        cv2.line(page, (tx, ty - arm), (tx, ty + arm), BLACK, max(1, round(2 * k)), cv2.LINE_AA)
        # Number beside the target, towards the middle of the screen.
        side = 1 if tx < L.w / 2 else -1
        label_x = tx + side * round(L.radius * 1.5) - (0 if side > 0 else round(30 * k))
        _text(page, str(i + 1), (label_x, ty + round(16 * k)), 1.6 * k, ring, max(2, round(4 * k)))

    # Camera picture with the points clicked so far.
    page[L.ey:L.ey + L.eh, L.ex:L.ex + L.ew] = cv2.resize(frame, (L.ew, L.eh), interpolation=cv2.INTER_AREA)
    cv2.rectangle(page, (L.ex - 1, L.ey - 1), (L.ex + L.ew, L.ey + L.eh), GREY, 1)
    page_points = [L.to_page(p) for p in clicked]
    if len(page_points) == 4:
        cv2.polylines(page, [np.array(page_points, np.int32)], True, GREEN, max(2, round(2 * k)), cv2.LINE_AA)
    for i, p in enumerate(page_points):
        cv2.circle(page, p, max(4, round(7 * k)), GREEN, -1, cv2.LINE_AA)
        _text(page, str(i + 1), (p[0] + round(10 * k), p[1] - round(10 * k)), 0.8 * k, GREEN)

    # Instructions above the picture.
    cx = L.w / 2
    if message:
        headline, colour = message, RED
    elif len(clicked) < 4:
        n = len(clicked)
        headline, colour = f"In the camera picture, click target {n + 1} ({TARGET_NAMES[n]})", YELLOW
    else:
        headline, colour = "Done. Press Enter to save, or r to start again.", GREEN
    _centred_text(page, headline, cx, L.ey - round(52 * k), 1.0 * k, colour, max(2, round(2 * k)))
    _centred_text(
        page,
        "The camera must see all 4 round targets in the corners of this screen.   r: start again   Esc: cancel",
        cx, L.ey - round(16 * k), 0.6 * k, WHITE, 1,
    )
    return page


def _screen_points(layout: _Layout, screen: Screen) -> list[tuple[float, float]]:
    """Where the 4 targets are on the real screen, in mouse coordinates."""
    rect = None
    if platform.system() == "Darwin":
        from . import macos

        rect = macos.content_rect(WINDOW)
    if rect is None:
        rect = (screen.x, screen.y, screen.width, screen.height)
    x, y, w, h = rect
    return [(x + tx * w / layout.w, y + ty * h / layout.h) for tx, ty in layout.targets]


def _pump(seconds: float) -> None:
    """Lets the window system finish an animation."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        cv2.waitKey(10)


def run_calibration(cap: cv2.VideoCapture, camera: str, screen: Screen) -> Calibration | None:
    """Shows the calibration page on `screen`. Returns None when cancelled."""
    ok, frame = cap.read()
    if not ok:
        return None
    frame_h, frame_w = frame.shape[:2]
    layout = _Layout(screen, frame_w, frame_h)

    clicked: list[tuple[float, float]] = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            point = layout.to_camera(x, y)
            if point is not None:
                clicked.append(point)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.imshow(WINDOW, _draw_page(layout, frame, clicked, None))
    cv2.waitKey(1)
    # Put the window on the chosen screen before it goes fullscreen.
    if platform.system() == "Darwin":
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

    result = None
    try:
        while True:
            ok, new_frame = cap.read()
            if ok:
                frame = new_frame
            message = None
            if len(clicked) == 4 and not is_valid_quad(clicked):
                message = "These 4 points do not form a screen shape. Press r and click again."
            cv2.imshow(WINDOW, _draw_page(layout, frame, clicked, message))
            key = cv2.waitKey(1) & 0xFF
            if key == KEY_ESC:
                break
            if key == ord("r"):
                clicked.clear()
            if key in KEY_ENTER and len(clicked) == 4 and message is None:
                result = Calibration(
                    camera=camera,
                    frame_size=(frame_w, frame_h),
                    screen=screen,
                    camera_points=list(clicked),
                    screen_points=_screen_points(layout, screen),
                )
                break
    finally:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        _pump(1.0)
        cv2.destroyWindow(WINDOW)
        _pump(0.3)

    if result is not None:
        result.save()
    return result
