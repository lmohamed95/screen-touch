from screen_touch.cameras import choose_camera

CAMERAS = [(0, "Phone Camera"), (1, "Laptop Camera")]


def answers(*values):
    it = iter(values)
    return lambda _prompt: next(it)


def test_typed_number_picks_that_camera():
    assert choose_camera(CAMERAS, ask=answers("1")) == (1, "Laptop Camera")


def test_enter_picks_the_camera_used_last_time():
    assert choose_camera(CAMERAS, "Laptop Camera", ask=answers("")) == (1, "Laptop Camera")


def test_enter_picks_the_first_camera_when_nothing_is_saved():
    assert choose_camera(CAMERAS, "Unplugged Camera", ask=answers("")) == (0, "Phone Camera")


def test_wrong_answers_are_asked_again():
    assert choose_camera(CAMERAS, ask=answers("7", "abc", "0")) == (0, "Phone Camera")
