"""Grabs frames from the camera."""
import argparse
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles as mp_drawing_styles
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

MODEL_PATH = "models/hand_landmarker.task"
HAND_CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS

# For static images:
IMAGE_FILES = []
if IMAGE_FILES:
  image_options = vision.HandLandmarkerOptions(
      base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
      running_mode=vision.RunningMode.IMAGE,
      num_hands=2,
      min_hand_detection_confidence=0.5,
  )
  with vision.HandLandmarker.create_from_options(image_options) as hands:
    for idx, file in enumerate(IMAGE_FILES):
      # Read an image, flip it around y-axis for correct handedness output.
      raw_image = cv2.imread(file)
      if raw_image is None:
        continue
      image = cv2.flip(raw_image, 1)
      # Convert the BGR image to RGB before processing.
      rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
      results = hands.detect(mp_image)

      # Print handedness and draw hand landmarks on the image.
      print('Handedness:', results.handedness)
      if not results.hand_landmarks:
        continue
      image_height, image_width, _ = image.shape
      annotated_image = image.copy()
      for hand_landmarks in results.hand_landmarks:
        print('hand_landmarks:', hand_landmarks)
        index_tip = hand_landmarks[HandLandmark.INDEX_FINGER_TIP]
        print(
            'Index finger tip coordinates: (',
            f'{index_tip.x * image_width}, '
            f'{index_tip.y * image_height})'
        )
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())
      cv2.imwrite(
          '/tmp/annotated_image' + str(idx) + '.png', cv2.flip(annotated_image, 1))
      # Draw hand world landmarks.
      if not results.hand_world_landmarks:
        continue
      for hand_world_landmarks in results.hand_world_landmarks:
        mp_drawing.plot_landmarks(
            hand_world_landmarks, HAND_CONNECTIONS, azimuth=5)

# For webcam / stream input:
parser = argparse.ArgumentParser()
parser.add_argument("--source", default="0")
args = parser.parse_args()
source = int(args.source) if args.source.isdigit() else args.source

cap = cv2.VideoCapture(source)
video_options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
last_timestamp_ms = -1

with vision.HandLandmarker.create_from_options(video_options) as hands:
  while cap.isOpened():
    success, image = cap.read()
    if not success:
      print("Ignoring empty camera frame.")
      # If loading a video, use 'break' instead of 'continue'.
      continue

    # Flip horizontally first for selfie-view display and accurate handedness.
    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    last_timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
    results = hands.detect_for_video(mp_image, last_timestamp_ms)

    # Draw the hand annotations and Left/Right label on the image.
    if results.hand_landmarks:
      h, w, _ = image.shape
      for idx, hand_landmarks in enumerate(results.hand_landmarks):
        mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())
        if results.handedness and idx < len(results.handedness):
          raw_label = results.handedness[idx][0].category_name
          # Flip Left/Right since the frame was horizontally mirrored for selfie view
          hand_label = "Right" if raw_label == "Left" else "Left"
          text_x = int(min(lm.x for lm in hand_landmarks) * w)
          text_y = max(25, int(min(lm.y for lm in hand_landmarks) * h) - 10)
          cv2.putText(
              image,
              hand_label,
              (text_x, text_y),
              cv2.FONT_HERSHEY_SIMPLEX,
              0.9,
              (0, 255, 0),
              2,
              cv2.LINE_AA,
          )
    cv2.imshow('MediaPipe Hands', image)
    if cv2.waitKey(5) & 0xFF == 27:
      break
cap.release()
cv2.destroyAllWindows()