"""Records palm crops and all 21 hand joint coordinates to CSV."""
import argparse
import csv
import os
import sys
from pathlib import Path

import cv2

# Allow importing modules from src/ when run as `python3 scripts/collect.py`
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera import Camera
from hand_tracker import HandTracker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record cropped palm images and 21 hand joint coordinates to CSV."
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (e.g. 0), stream URL (e.g. http://<ip>:8080/video), or video file",
    )
    parser.add_argument(
        "--output-dir",
        default="palm_frames",
        help="Output directory for images/ and joints.csv (default: palm_frames)",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=5,
        help="Save every Nth frame (default: 5)",
    )
    args = parser.parse_args()

    img_dir = os.path.join(args.output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "joints.csv")

    camera = Camera(args.source)
    tracker = HandTracker(num_hands=1)
    frame_count = 0
    saved_count = 0
    palm_landmarks = (0, 1, 5, 9, 13, 17)

    try:
        with open(csv_path, mode="w", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            header = ["filename"]
            for i in range(21):
                header.extend([f"x_{i}", f"y_{i}", f"z_{i}"])
            csv_writer.writerow(header)

            while (frame := camera.read()) is not None:
                hands = tracker.detect(frame)
                if hands:
                    landmarks = hands[0]
                    h, w, _ = frame.shape
                    x_coords = [int(landmarks[i].x * w) for i in palm_landmarks]
                    y_coords = [int(landmarks[i].y * h) for i in palm_landmarks]
                    x_min = max(0, min(x_coords) - 20)
                    y_min = max(0, min(y_coords) - 20)
                    x_max = min(w, max(x_coords) + 20)
                    y_max = min(h, max(y_coords) + 20)

                    # Save clean palm crop + 21 joint coordinates every Nth frame
                    palm_crop = frame[y_min:y_max, x_min:x_max]
                    if palm_crop.size > 0 and frame_count % args.every == 0:
                        filename = f"palm_{saved_count:04d}.jpg"
                        palm_resized = cv2.resize(palm_crop, (224, 224))
                        cv2.imwrite(os.path.join(img_dir, filename), palm_resized)

                        row = [filename]
                        for lm in landmarks:
                            row.extend([lm.x, lm.y, lm.z])
                        csv_writer.writerow(row)
                        saved_count += 1

                    tracker.draw(frame, landmarks)
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                frame_count += 1
                cv2.imshow("Palm & Joints Capture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved_count} samples to {args.output_dir}")


if __name__ == "__main__":
    main()
