"""Lists the connected cameras and asks which one to use."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable

import cv2

Camera = tuple[int, str]  # (OpenCV index, name)


def _mac_cameras() -> list[Camera]:
    """Camera names on macOS, in the order OpenCV numbers them.

    OpenCV sorts the cameras by their unique ID, so sorting the system list
    the same way gives the matching index for each name.
    """
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
        items = json.loads(out).get("SPCameraDataType", [])
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    items.sort(key=lambda item: item.get("spcamera_unique-id", ""))
    return [(i, item.get("_name", f"Camera {i}")) for i, item in enumerate(items)]


def _probe_cameras(limit: int = 4) -> list[Camera]:
    """Fallback without names: try to open the first few indexes."""
    found = []
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            found.append((i, f"Camera {i}"))
        cap.release()
    return found


def list_cameras() -> list[Camera]:
    if platform.system() == "Darwin":
        cameras = _mac_cameras()
        if cameras:
            return cameras
    return _probe_cameras()


def choose_camera(
    cameras: list[Camera],
    last_name: str = "",
    ask: Callable[[str], str] = input,
) -> Camera:
    """Asks which camera to use. Enter picks the one used last time."""
    default = next((c for c in cameras if c[1] == last_name), cameras[0])
    print("Cameras:")
    for index, name in cameras:
        print(f"  {index}: {name}")
    valid = {index: (index, name) for index, name in cameras}
    while True:
        try:
            answer = ask(f"Which camera? [{default[0]}]: ").strip()
        except EOFError:
            return default
        if not answer:
            return default
        if answer.isdigit() and int(answer) in valid:
            return valid[int(answer)]
        print(f"Type one of: {', '.join(str(i) for i in valid)}")


def pick_camera(requested: int | None, last_name: str = "") -> Camera:
    """The camera to open: the --camera value, or the user's answer."""
    if requested is not None:
        return requested, f"Camera {requested}"
    cameras = list_cameras()
    if not cameras:
        return 0, "Camera 0"
    if len(cameras) == 1:
        return cameras[0]
    if not sys.stdin.isatty():
        # Nobody to ask: reuse the last choice, or the first camera.
        return next((c for c in cameras if c[1] == last_name), cameras[0])
    return choose_camera(cameras, last_name)
