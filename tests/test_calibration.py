import numpy as np

from screen_touch.calibration import Calibration, is_valid_quad
from screen_touch.cursor import OneEuroFilter
from screen_touch.screens import Screen

SCREEN = Screen("TV", 0, 0, 1920, 1080)
# The screen seen at an angle by a 1280x720 camera.
CAMERA_POINTS = [(400.0, 200.0), (900.0, 230.0), (880.0, 520.0), (410.0, 480.0)]
SCREEN_POINTS = [(75.0, 75.0), (1845.0, 75.0), (1845.0, 1005.0), (75.0, 1005.0)]


def make() -> Calibration:
    return Calibration("cam", (1280, 720), SCREEN, CAMERA_POINTS, SCREEN_POINTS)


def test_clicked_points_map_to_their_targets():
    c = make()
    for cam, scr in zip(CAMERA_POINTS, SCREEN_POINTS):
        assert np.allclose(c.to_screen(cam), scr, atol=0.01)


def test_point_inside_the_quad_lands_inside_the_screen():
    x, y = make().to_screen((650, 360))
    assert 0 < x < 1920 and 0 < y < 1080


def test_clamp_keeps_near_points_and_drops_far_ones():
    c = make()
    assert c.clamp(500, 500) == (500, 500)
    assert c.clamp(-30, 1100) == (0, 1079)  # just outside: moved to the edge
    assert c.clamp(-500, 500) is None  # far outside: ignored


def test_crop_surrounds_the_screen_and_stays_in_the_frame():
    x0, y0, x1, y1 = make().crop()
    assert 0 <= x0 < 400 and 0 <= y0 < 200
    assert 900 < x1 <= 1280 and 520 < y1 <= 720


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "calibration.json"
    make().save(path)
    loaded = Calibration.load(path)
    assert loaded is not None
    assert loaded.matches("cam", (1280, 720), SCREEN)
    assert not loaded.matches("other cam", (1280, 720), SCREEN)
    assert not loaded.matches("cam", (1280, 720), Screen("TV", 0, 0, 1280, 720))
    assert np.allclose(loaded.to_screen(CAMERA_POINTS[2]), SCREEN_POINTS[2], atol=0.01)


def test_missing_or_broken_file_loads_as_none(tmp_path):
    assert Calibration.load(tmp_path / "nope.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert Calibration.load(bad) is None


def test_quad_validation():
    assert is_valid_quad(CAMERA_POINTS)
    crossed = [CAMERA_POINTS[0], CAMERA_POINTS[2], CAMERA_POINTS[1], CAMERA_POINTS[3]]
    assert not is_valid_quad(crossed)
    assert not is_valid_quad([(10, 10), (12, 10), (12, 12), (10, 12)])  # too small


def test_filter_steadies_a_shaky_still_point():
    rng = np.random.default_rng(1)
    f = OneEuroFilter(min_cutoff=0.7)
    out = [f((500 + rng.normal(0, 5), 300 + rng.normal(0, 5)), i / 30) for i in range(120)]
    assert np.std([p[0] for p in out[30:]]) < 2.5  # input noise is 5


def test_filter_follows_a_fast_move():
    f = OneEuroFilter(min_cutoff=0.7)
    for i in range(30):
        f((100, 100), i / 30)
    for i in range(30, 60):
        out = f((1500, 100), i / 30)
    assert abs(out[0] - 1500) < 30  # arrives within a second


def test_filter_reset_forgets_the_old_position():
    f = OneEuroFilter()
    f((0, 0), 0.0)
    f.reset()
    assert tuple(f((900, 900), 5.0)) == (900, 900)


def test_pinch_hold_reports_once_after_a_steady_hold():
    from screen_touch.calibration import PinchHold

    h = PinchHold(hold_seconds=0.8, max_move=25)
    assert h.update((100, 100), True, 0.0) is None
    assert h.update((102, 99), True, 0.4) is None
    assert 0.4 < h.progress < 0.6
    assert h.update((101, 101), True, 0.85) == (101.0, 100.0)  # median of the hold
    # Still pinching: nothing more until the hand opens.
    assert h.update((101, 101), True, 2.0) is None
    assert h.update((101, 101), False, 2.1) is None
    assert h.update((300, 300), True, 2.2) is None
    assert h.update((300, 300), True, 3.1) == (300.0, 300.0)


def test_pinch_hold_restarts_when_the_hand_moves_or_opens():
    from screen_touch.calibration import PinchHold

    h = PinchHold(hold_seconds=0.8, max_move=25)
    h.update((100, 100), True, 0.0)
    assert h.update((200, 100), True, 0.7) is None  # moved: the count starts again
    assert h.update((200, 100), True, 0.9) is None
    assert h.update((200, 100), False, 1.0) is None  # opened
    assert h.progress == 0.0
    assert h.update(None, True, 1.1) is None  # hand not seen
