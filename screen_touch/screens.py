"""Lists the connected screens and asks which one to control."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass

from .prompts import ask_choice


@dataclass(frozen=True)
class Screen:
    """A screen, in the coordinates the mouse uses (top-left origin)."""

    name: str
    x: int
    y: int
    width: int
    height: int

    def label(self) -> str:
        return f"{self.name} ({self.width} x {self.height})"


def _mac_screens() -> list[Screen]:
    import Quartz
    from AppKit import NSScreen

    names = {}
    for ns_screen in NSScreen.screens():
        number = ns_screen.deviceDescription().get("NSScreenNumber")
        names[int(number)] = str(ns_screen.localizedName())

    # The online list also works while the displays sleep. Mirrored displays
    # show the same picture and share the same area, so only one is kept.
    _err, display_ids, _count = Quartz.CGGetOnlineDisplayList(16, None, None)
    screens = []
    seen_areas = set()
    for display_id in display_ids:
        b = Quartz.CGDisplayBounds(display_id)
        area = (int(b.origin.x), int(b.origin.y), int(b.size.width), int(b.size.height))
        if Quartz.CGDisplayMirrorsDisplay(display_id) or area in seen_areas:
            continue
        seen_areas.add(area)
        screens.append(Screen(names.get(int(display_id), f"Screen {len(screens)}"), *area))
    return screens


def _other_screens() -> list[Screen]:
    from screeninfo import get_monitors

    return [
        Screen(m.name or f"Screen {i}", m.x, m.y, m.width, m.height)
        for i, m in enumerate(get_monitors())
    ]


def list_screens() -> list[Screen]:
    try:
        return _mac_screens() if platform.system() == "Darwin" else _other_screens()
    except Exception as exc:
        print(f"Could not list the screens ({exc}).")
        return []


def pick_screen(last_name: str = "") -> Screen | None:
    """The screen to control. Asks when more than one is connected."""
    screens = list_screens()
    if not screens:
        return None
    default = next((i for i, s in enumerate(screens) if s.name == last_name), 0)
    if len(screens) == 1 or not sys.stdin.isatty():
        return screens[default]
    choice = ask_choice(
        "Screens (pick the one you want to control with your hand):",
        [s.label() for s in screens],
        default,
    )
    return screens[choice]
