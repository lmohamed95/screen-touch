from screen_touch.gestures import ClickDrag
from screen_touch.settings import Settings


class FakeMouse:
    def __init__(self):
        self.pressed = False
        self.log = []

    def move(self, x, y):
        self.log.append(("move", x, y))

    def press(self, x, y):
        if not self.pressed:
            self.pressed = True
            self.log.append(("press", x, y))

    def release(self):
        if self.pressed:
            self.pressed = False
            self.log.append(("release",))


def make(frames=2, freeze_ms=250):
    mouse = FakeMouse()
    return mouse, ClickDrag(mouse, Settings(frames=frames, freeze_ms=freeze_ms))


def test_open_hand_moves_the_cursor():
    mouse, g = make()
    g.update((10, 10), None, 0.00)
    g.update((20, 10), None, 0.03)
    assert mouse.log == [("move", 10, 10), ("move", 20, 10)]
    assert g.state == "idle"


def test_quick_pinch_clicks_where_the_cursor_was_before_the_pinch():
    mouse, g = make(frames=2)
    g.update((100, 100), None, 0.00)  # steady
    g.update((103, 104), None, 0.03)  # fingers closing: the point slips
    g.update((106, 108), "down", 0.06)  # pinch confirmed after 2 frames
    assert mouse.log[-1] == ("press", 100, 100)
    assert g.state == "pressed"
    g.update((109, 110), None, 0.10)  # still frozen: no move
    g.update((109, 110), "up", 0.15)
    assert mouse.log[-2:] == [("press", 100, 100), ("release",)]
    assert g.state == "idle"


def test_held_pinch_becomes_a_drag():
    mouse, g = make(frames=1, freeze_ms=250)
    g.update((100, 100), None, 0.00)
    g.update((100, 100), "down", 0.03)
    g.update((150, 100), None, 0.10)  # frozen
    assert mouse.log[-1][0] == "press"
    g.update((200, 100), None, 0.40)  # freeze over: dragging
    assert g.state == "dragging"
    assert mouse.log[-1] == ("move", 200, 100)
    g.update((300, 120), "up", 0.60)
    assert mouse.log[-2:] == [("move", 300, 120), ("release",)]


def test_hand_lost_during_a_drag_releases_the_button():
    mouse, g = make(frames=1)
    g.update((100, 100), None, 0.00)
    g.update((100, 100), "down", 0.03)
    g.update((200, 100), None, 0.50)
    g.update(None, None, 0.55)  # hand missing, pinch still held by the detector
    assert mouse.pressed
    g.update(None, "up", 0.80)  # detector gives up
    assert not mouse.pressed
    assert mouse.log[-1] == ("release",)


def test_pinch_outside_the_screen_does_nothing():
    mouse, g = make()
    g.update(None, "down", 0.0)
    g.update(None, "up", 0.2)
    assert mouse.log == []


def test_cancel_releases_the_button():
    mouse, g = make(frames=1)
    g.update((5, 5), None, 0.0)
    g.update((5, 5), "down", 0.03)
    g.cancel()
    assert not mouse.pressed
