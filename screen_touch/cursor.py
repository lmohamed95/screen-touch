"""Cursor smoothing and the mouse itself."""

from __future__ import annotations

import math
import platform
import time

import numpy as np


class OneEuroFilter:
    """Smooths a moving point: steady when still, quick when it moves fast.

    `min_cutoff` (Hz) sets how much a still point is smoothed: lower is
    smoother but lags more. `beta` raises the cutoff with speed, so fast
    movements are not delayed.
    """

    def __init__(self, min_cutoff: float = 0.7, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx = np.zeros(2)
        self._t = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, point, t: float) -> np.ndarray:
        """Feed a point (x, y) seen at time `t` in seconds. Returns the smoothed point."""
        x = np.asarray(point, dtype=float)
        if self._x is None or t <= self._t:
            self._x, self._dx, self._t = x, np.zeros(2), t
            return x
        dt = t - self._t
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * ((x - self._x) / dt) + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x


class MacMouse:
    """The real mouse pointer on macOS, through Quartz events."""

    # A second pinch this soon and this close to the first is a double click.
    DOUBLE_CLICK_SECONDS = 0.6
    DOUBLE_CLICK_PIXELS = 80

    def __init__(self):
        import Quartz

        self._q = Quartz
        self.pressed = False
        self._pos = (0.0, 0.0)
        self._clicks = 1
        self._last_press = (-1e9, (0.0, 0.0))

    def _post(self, kind: int, clicks: int | None = None) -> None:
        q = self._q
        event = q.CGEventCreateMouseEvent(None, kind, self._pos, q.kCGMouseButtonLeft)
        if clicks is not None:
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventClickState, clicks)
        q.CGEventPost(q.kCGHIDEventTap, event)

    def move(self, x: float, y: float) -> None:
        self._pos = (float(x), float(y))
        # With the button held, macOS expects drag events instead of moves.
        q = self._q
        self._post(q.kCGEventLeftMouseDragged if self.pressed else q.kCGEventMouseMoved)

    def press(self, x: float, y: float) -> None:
        if self.pressed:
            return
        self._pos = (float(x), float(y))
        last_time, last_pos = self._last_press
        now = time.monotonic()
        near = math.dist(self._pos, last_pos) <= self.DOUBLE_CLICK_PIXELS
        self._clicks = 2 if near and now - last_time <= self.DOUBLE_CLICK_SECONDS else 1
        self._last_press = (now, self._pos)
        self._post(self._q.kCGEventLeftMouseDown, self._clicks)
        self.pressed = True

    def release(self) -> None:
        if self.pressed:
            self._post(self._q.kCGEventLeftMouseUp, self._clicks)
            self.pressed = False


class PynputMouse:
    """The real mouse pointer on Windows and Linux."""

    def __init__(self):
        from pynput.mouse import Button, Controller

        self._controller = Controller()
        self._left = Button.left
        self.pressed = False

    def move(self, x: float, y: float) -> None:
        self._controller.position = (int(round(x)), int(round(y)))

    def press(self, x: float, y: float) -> None:
        if not self.pressed:
            self.move(x, y)
            self._controller.press(self._left)
            self.pressed = True

    def release(self) -> None:
        if self.pressed:
            self._controller.release(self._left)
            self.pressed = False


def make_mouse():
    return MacMouse() if platform.system() == "Darwin" else PynputMouse()
