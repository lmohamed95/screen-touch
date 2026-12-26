"""Single-hand tracking with the MediaPipe Tasks hand landmarker."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .settings import ROOT

# Model bundle listed in the MediaPipe hand landmarker guide.
MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full"
    "/resolve/main/hand_landmarker.task"
)
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (c.start, c.end)
    for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
]


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Download the hand model on first run."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the hand model to {path} ...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Could not download the hand model ({exc}).\n"
            f"Download it by hand and save it as {path}:\n  {MODEL_URL}"
        ) from exc
    return path


class HandTracker:
    """Finds one hand in a BGR frame and returns its 21 landmarks in pixels."""

    def __init__(self, model_path: Path | None = None):
        model = (model_path or ensure_model()).read_bytes()
        options = mp.tasks.vision.HandLandmarkerOptions(
            # Passed as bytes so odd characters in the folder path cannot
            # break model loading.
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(
        self,
        frame_bgr: np.ndarray,
        crop: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray | None:
        """Returns a (21, 2) float array of pixel coordinates, or None.

        `crop` is (x0, y0, x1, y1). Only that part of the frame is searched,
        which makes a distant hand larger for the model and ignores people
        outside it. The returned coordinates are still in the full frame.
        """
        x0 = y0 = 0
        if crop is not None:
            x0, y0, x1, y1 = crop
            frame_bgr = frame_bgr[y0:y1, x0:x1]
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps in milliseconds.
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts

        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        return np.array(
            [(lm.x * w + x0, lm.y * h + y0) for lm in result.hand_landmarks[0]],
            dtype=np.float32,
        )

    def close(self) -> None:
        self._landmarker.close()
