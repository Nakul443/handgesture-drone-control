"""Centres and scales hand landmark points."""
"""Turns 21 hand landmarks into 42 normalized numbers for the model."""
import numpy as np


def preprocess(landmarks, width: int, height: int) -> np.ndarray:
    """Return a (42,) float32 array: x, y of each point, wrist at the origin."""
    # Convert to pixels so a non-square frame doesn't stretch the hand
    points = np.array(
        [(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float32
    )
    points -= points[0]  # point 0 is the wrist

    # Divide by the farthest point's distance so hand size doesn't matter
    scale = np.linalg.norm(points, axis=1).max()
    if scale > 0:
        points /= scale

    return points.flatten()