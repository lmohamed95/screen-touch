"""Draws the tracked hand onto a camera frame."""

from __future__ import annotations

import cv2
import numpy as np

from .pinch import INDEX_TIP, THUMB_TIP, pinch_point
from .tracker import HAND_CONNECTIONS

# BGR colours.
GREEN = (90, 200, 90)
RED = (70, 70, 235)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)
YELLOW = (60, 220, 250)


def draw_hand(frame: np.ndarray, pts: np.ndarray, pinched: bool, k: float = 1.0) -> None:
    """Draws the 21 landmarks, the pinch line and the pinch point (in place).

    `k` scales line widths and dot sizes.
    """
    colour = RED if pinched else GREEN
    p = pts.astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(p[a]), tuple(p[b]), GREY, max(1, round(2 * k)), cv2.LINE_AA)
    for x, y in p:
        cv2.circle(frame, (int(x), int(y)), max(2, round(4 * k)), WHITE, -1, cv2.LINE_AA)
    # The pinch itself: thumb tip, index tip, and the point the cursor follows.
    cv2.line(frame, tuple(p[THUMB_TIP]), tuple(p[INDEX_TIP]), colour, max(2, round(3 * k)), cv2.LINE_AA)
    for i in (THUMB_TIP, INDEX_TIP):
        cv2.circle(frame, tuple(p[i]), round(8 * k), colour, -1, cv2.LINE_AA)
    mid = tuple(pinch_point(pts).astype(int))
    cv2.circle(frame, mid, round(10 * k), YELLOW, max(2, round(2 * k)), cv2.LINE_AA)
