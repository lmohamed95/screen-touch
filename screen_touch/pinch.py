"""Pinch value and the open/pinched state machine."""

from __future__ import annotations

import numpy as np

from .settings import Settings

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
PINKY_MCP = 17

# While pinched, the hand may vanish for this many frames (a tracking glitch)
# before the pinch is released.
LOST_FRAMES = 5


def pinch_ratio(pts: np.ndarray) -> float | None:
    """Thumb-tip to index-tip distance divided by hand size.

    `pts` is a (21, 2) array in pixels. Hand size is the longest side of the
    palm triangle (wrist, index knuckle, pinky knuckle). The longest side
    shrinks the least when the hand tilts away from the camera, so the value
    stays comparable across distances and hand angles.
    """
    palm = pts[[WRIST, INDEX_MCP, PINKY_MCP]]
    size = max(
        np.linalg.norm(palm[0] - palm[1]),
        np.linalg.norm(palm[0] - palm[2]),
        np.linalg.norm(palm[1] - palm[2]),
    )
    if size < 1e-6:
        return None
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP]) / size)


def pinch_point(pts: np.ndarray) -> np.ndarray:
    """Midpoint between thumb tip and index tip, in pixels."""
    return (pts[THUMB_TIP] + pts[INDEX_TIP]) / 2.0


class PinchDetector:
    """Open/pinched state with two thresholds and a frame count.

    The state changes to pinched only after the value stays below
    `close_thr` for `frames` frames in a row, and back to open only after it
    stays above `open_thr` for `frames` frames in a row. Values between the
    two thresholds never change the state.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pinched = False
        self._streak = 0
        self._missing = 0

    def reset(self) -> str | None:
        """Forget the hand. Returns "up" if a pinch was in progress."""
        was_pinched = self.pinched
        self.pinched = False
        self._streak = 0
        self._missing = 0
        return "up" if was_pinched else None

    def update(self, ratio: float | None) -> str | None:
        """Feed one frame. Returns "down", "up", or None when nothing changed.

        Pass None when no hand is visible. A pinch survives a few missing
        frames, then it is released.
        """
        if ratio is None:
            if self.pinched and self._missing < LOST_FRAMES:
                self._missing += 1
                return None
            return self.reset()
        self._missing = 0

        s = self.settings
        if self.pinched:
            wants_change = ratio > s.open_thr
        else:
            wants_change = ratio < s.close_thr

        self._streak = self._streak + 1 if wants_change else 0
        if self._streak < s.frames:
            return None

        self._streak = 0
        self.pinched = not self.pinched
        return "down" if self.pinched else "up"
