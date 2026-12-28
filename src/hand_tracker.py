"""Turns a frame into 21 hand landmarks using MediaPipe."""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from camera import Camera

MODEL_PATH = "models/hand_landmarker.task"


class HandTracker:
    def __init__(self, model_path: str = MODEL_PATH) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,  # one hand controls the drone
            min_hand_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp_ms = -1

    def detect(self, frame):
        """Return a list of 21 landmarks, or None if no hand is visible."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps
        self.last_timestamp_ms = max(
            self.last_timestamp_ms + 1, int(time.monotonic() * 1000)
        )
        result = self.landmarker.detect_for_video(image, self.last_timestamp_ms)
        return result.hand_landmarks[0] if result.hand_landmarks else None

    def draw(self, frame, landmarks) -> None:
        vision.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
        )

    def close(self) -> None:
        self.landmarker.close()


def main() -> None:
    camera = Camera()
    tracker = HandTracker()
    try:
        while (frame := camera.read()) is not None:
            landmarks = tracker.detect(frame)
            if landmarks:
                tracker.draw(frame, landmarks)
            cv2.imshow("Hand tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()