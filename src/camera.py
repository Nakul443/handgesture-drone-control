"""Grabs frames from a webcam, stream URL or video file."""
import os

import cv2


class Camera:
    def __init__(self, source: str | None = None) -> None:
        raw = source or os.environ.get("CAMERA_SOURCE", "0")
        self.cap = cv2.VideoCapture(int(raw) if raw.isdigit() else raw)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {raw!r}")

    def read(self):
        """Return the next frame, or None when the stream ends."""
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()