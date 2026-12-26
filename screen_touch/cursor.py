"""Cursor smoothing and the mouse itself."""

from __future__ import annotations

import math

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


class Mouse:
    """The real mouse pointer."""

    def __init__(self):
        from pynput.mouse import Button, Controller

        self._controller = Controller()
        self._left = Button.left
        self.pressed = False

    def move(self, x: float, y: float) -> None:
        # While the button is held, pynput sends this as a drag.
        self._controller.position = (int(round(x)), int(round(y)))

    def press(self) -> None:
        if not self.pressed:
            self._controller.press(self._left)
            self.pressed = True

    def release(self) -> None:
        if self.pressed:
            self._controller.release(self._left)
            self.pressed = False
