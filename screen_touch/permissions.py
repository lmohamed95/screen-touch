"""Detects the OS and says which permissions to enable."""

from __future__ import annotations

import ctypes
import os
import platform

_TERMINAL_NAMES = {
    "vscode": "Visual Studio Code",
    "Apple_Terminal": "Terminal",
    "iTerm.app": "iTerm",
    "WarpTerminal": "Warp",
    "ghostty": "Ghostty",
}


def _host_app() -> str:
    """The app macOS will list in its privacy settings for this process."""
    name = _TERMINAL_NAMES.get(os.environ.get("TERM_PROGRAM", ""))
    if name:
        return f'"{name}" (the app this was launched from)'
    return "the terminal app you launch this from"


def mac_accessibility_granted() -> bool | None:
    """True/False on macOS, None when it cannot be checked."""
    if platform.system() != "Darwin":
        return None
    try:
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(lib.AXIsProcessTrusted())
    except Exception:
        return None


def report() -> str:
    """Permission instructions for the current OS."""
    system = platform.system()

    if system == "Darwin":
        app = _host_app()
        granted = mac_accessibility_granted()
        status = {True: "granted", False: "NOT granted yet", None: "unknown"}[granted]
        return "\n".join(
            [
                f"OS: macOS {platform.mac_ver()[0]}",
                "  Camera (needed now):",
                "    System Settings > Privacy & Security > Camera",
                f"    Turn on {app}.",
                "    The first run shows a prompt. Click Allow, then run again.",
                f"  Accessibility (needed from Phase 2, to move the mouse): {status}",
                "    System Settings > Privacy & Security > Accessibility",
                f"    Turn on {app}, then restart that app.",
            ]
        )

    if system == "Windows":
        return "\n".join(
            [
                f"OS: Windows {platform.release()}",
                "  Camera (needed now):",
                "    Settings > Privacy & security > Camera",
                '    Turn on "Camera access" and "Let desktop apps access your camera".',
                "  Mouse control (from Phase 2): no permission needed.",
                "    Windows running as administrator can only be controlled if",
                "    this program also runs as administrator.",
            ]
        )

    session = os.environ.get("XDG_SESSION_TYPE", "unknown")
    lines = [
        f"OS: {system} {platform.release()} (session: {session})",
        "  Camera (needed now):",
        "    Your user must be able to read /dev/video*. If the camera does not",
        "    open, run: sudo usermod -aG video $USER  (then log out and back in)",
        "  Mouse control (from Phase 2):",
        "    Works on X11 without extra permissions.",
    ]
    if session == "wayland":
        lines.append(
            "    You are on Wayland, which blocks simulated mouse input. "
            "Log in with an X11 session."
        )
    return "\n".join(lines)


def camera_help() -> str:
    """Shown when the camera cannot be opened."""
    return (
        "The camera could not be opened.\n"
        "  1. Enable the camera permission listed above. If a prompt just\n"
        "     appeared, click Allow and run again.\n"
        "  2. Close other apps that use the camera (Zoom, Teams, a browser tab).\n"
        "  3. Try another camera with --camera 1 (on a Mac, index 0 can be an iPhone)."
    )
