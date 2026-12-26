"""Tunable values, saved between runs so slider tuning is not lost."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "settings.json"

# The opening threshold must sit above the closing one, or the state would
# flip back and forth on a single value.
MIN_GAP = 0.02


@dataclass
class Settings:
    # Pinch value = thumb-to-index distance / hand size.
    close_thr: float = 0.25  # below this for `frames` frames -> pinched
    open_thr: float = 0.40  # above this for `frames` frames -> open
    frames: int = 3
    # Cursor smoothing, 1 (fast, shaky) to 10 (steady, slower).
    smoothing: int = 3
    # The cursor stays still this long after a pinch starts. A pinch released
    # within this time is a click; a longer one becomes a drag.
    freeze_ms: int = 250
    # Names of the camera and screen used last time (the default answers).
    camera: str = ""
    screen: str = ""

    def normalize(self) -> None:
        self.close_thr = min(max(self.close_thr, 0.0), 1.0 - MIN_GAP)
        self.open_thr = min(max(self.open_thr, self.close_thr + MIN_GAP), 1.0)
        self.frames = min(max(int(self.frames), 1), 10)
        self.smoothing = min(max(int(self.smoothing), 1), 10)
        self.freeze_ms = min(max(int(self.freeze_ms), 0), 2000)

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        settings = cls()
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            for f in fields(cls):
                value = data.get(f.name)
                default = getattr(settings, f.name)
                if isinstance(default, str):
                    if isinstance(value, str):
                        setattr(settings, f.name, value)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    setattr(settings, f.name, type(default)(value))
        settings.normalize()
        return settings

    def save(self, path: Path = SETTINGS_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
