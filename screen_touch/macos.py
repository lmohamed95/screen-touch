"""macOS-only helpers. Import this module only when running on macOS."""

from __future__ import annotations

from AppKit import NSApplication, NSMakeRect, NSScreen
from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
from Foundation import NSProcessInfo

# NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleDisplaySleepDisabled
_ACTIVITY_OPTIONS = 0x00FFFFFF | 0xFF00000000 | (1 << 40)

_activity = None


def keep_awake() -> None:
    """Keeps the program at full speed while minimized, and the display on."""
    global _activity
    if _activity is None:
        _activity = NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
            _ACTIVITY_OPTIONS, "hand tracking"
        )


def request_accessibility() -> bool:
    """True when mouse control is allowed. Shows the system prompt when it is not."""
    return bool(AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True}))


def _window(title: str):
    for window in NSApplication.sharedApplication().windows():
        if window.title() == title:
            return window
    return None


def _primary_height() -> float:
    # Cocoa measures y upward from the bottom of the primary screen. Mouse
    # coordinates are measured downward from its top.
    return NSScreen.screens()[0].frame().size.height


def activate() -> None:
    """Brings this program to the front so its windows receive key presses."""
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)


def place_window(title: str, x: float, y: float, width: float, height: float) -> None:
    """Moves a window. Coordinates are in mouse coordinates (top-left origin)."""
    window = _window(title)
    if window is not None:
        window.setFrame_display_(
            NSMakeRect(x, _primary_height() - y - height, width, height), True
        )


def content_rect(title: str) -> tuple[float, float, float, float] | None:
    """Where a window's picture really is on screen: (x, y, width, height)."""
    window = _window(title)
    if window is None:
        return None
    view = window.contentView()
    rect = window.convertRectToScreen_(view.convertRect_toView_(view.bounds(), None))
    return (
        rect.origin.x,
        _primary_height() - rect.origin.y - rect.size.height,
        rect.size.width,
        rect.size.height,
    )
