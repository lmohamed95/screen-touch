"""Turns the pinch and the cursor position into clicks and drags."""

from __future__ import annotations

from collections import deque

from .settings import Settings

Point = tuple[float, float]


class ClickDrag:
    """Quick pinch = click. Held pinch = drag.

    When a pinch starts, the button goes down at the place the cursor was
    just before the fingers began to close, and the cursor stays there for
    `freeze_ms`. Releasing within that time is a click with no slip. Holding
    longer lets the cursor move again with the button down, which is a drag.
    """

    def __init__(self, mouse, settings: Settings):
        self.mouse = mouse
        self.settings = settings
        self._recent: deque[Point] = deque(maxlen=12)
        self._frozen = False
        self._frozen_until = 0.0

    @property
    def state(self) -> str:
        """ "idle", "pressed" (button down, cursor frozen) or "dragging"."""
        if not self.mouse.pressed:
            return "idle"
        return "pressed" if self._frozen else "dragging"

    def update(self, cursor: Point | None, event: str | None, now: float) -> None:
        """Feed one frame.

        `cursor` is the smoothed screen position, or None when the hand is not
        over the screen. `event` is "down" or "up" when the pinch state just
        changed. `now` is the time in seconds.
        """
        self._frozen = self.mouse.pressed and now < self._frozen_until
        if cursor is None:
            self._recent.clear()
        else:
            self._recent.append(cursor)

        if event == "down":
            if cursor is not None and not self.mouse.pressed:
                # Where the cursor was before the fingers started closing.
                back = min(self.settings.frames + 1, len(self._recent))
                self.mouse.press(*self._recent[-back])
                self._frozen_until = now + self.settings.freeze_ms / 1000.0
                self._frozen = self.settings.freeze_ms > 0
        elif event == "up":
            if self.mouse.pressed:
                if cursor is not None and not self._frozen:
                    self.mouse.move(*cursor)  # finish the drag where the hand is
                self.mouse.release()
        elif cursor is not None and not self._frozen:
            self.mouse.move(*cursor)

    def cancel(self) -> None:
        """Lets go of the button, for pause, recalibration and quit."""
        self.mouse.release()
        self._recent.clear()
