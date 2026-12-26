import numpy as np

from screen_touch.pinch import (
    INDEX_MCP,
    INDEX_TIP,
    LOST_FRAMES,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
    PinchDetector,
    pinch_ratio,
)
from screen_touch.settings import MIN_GAP, Settings


def hand(gap: float, scale: float = 1.0) -> np.ndarray:
    """A fake hand: palm 100 units long, fingertips `gap` units apart."""
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[WRIST] = (0, 0)
    pts[INDEX_MCP] = (30, -100)
    pts[PINKY_MCP] = (-40, -80)
    pts[THUMB_TIP] = (60, -120)
    pts[INDEX_TIP] = (60 + gap, -120)
    return pts * scale


def feed(detector: PinchDetector, values) -> list:
    return [detector.update(v) for v in values]


def test_ratio_does_not_depend_on_hand_distance():
    near = pinch_ratio(hand(30, scale=3.0))
    far = pinch_ratio(hand(30, scale=0.3))
    assert near is not None and far is not None
    assert abs(near - far) < 1e-4


def test_ratio_is_none_for_a_collapsed_hand():
    assert pinch_ratio(np.zeros((21, 2), dtype=np.float32)) is None


def test_pinch_needs_consecutive_frames():
    d = PinchDetector(Settings(close_thr=0.25, open_thr=0.40, frames=3))
    # Two low frames, one high frame, then two more low frames: never three in a row.
    assert feed(d, [0.1, 0.1, 0.5, 0.1, 0.1]) == [None] * 5
    assert not d.pinched
    assert d.update(0.1) == "down"
    assert d.pinched


def test_values_between_thresholds_keep_the_state():
    d = PinchDetector(Settings(close_thr=0.25, open_thr=0.40, frames=2))
    assert feed(d, [0.3] * 10) == [None] * 10  # not low enough to pinch
    assert feed(d, [0.1, 0.1]) == [None, "down"]
    assert feed(d, [0.3] * 10) == [None] * 10  # not high enough to release
    assert d.pinched
    assert feed(d, [0.5, 0.5]) == [None, "up"]
    assert not d.pinched


def test_losing_the_hand_releases_the_pinch_after_a_short_wait():
    d = PinchDetector(Settings(frames=1))
    assert d.update(0.1) == "down"
    assert feed(d, [None] * LOST_FRAMES) == [None] * LOST_FRAMES  # still held
    assert d.update(None) == "up"
    assert not d.pinched
    assert d.update(None) is None


def test_a_short_tracking_glitch_keeps_the_pinch():
    d = PinchDetector(Settings(frames=1))
    assert d.update(0.1) == "down"
    assert feed(d, [None, None, 0.1, None, 0.1]) == [None] * 5
    assert d.pinched


def test_settings_keep_open_above_close():
    s = Settings(close_thr=0.5, open_thr=0.2, frames=99)
    s.normalize()
    assert s.open_thr >= s.close_thr + MIN_GAP - 1e-9
    assert s.frames == 10
