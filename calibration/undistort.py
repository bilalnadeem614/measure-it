"""Load the saved camera parameters and undistort images.

Known limitation: the calibration photos have a different frame size from the
dataset photos. When an image size differs from the calibration size, the
principal point is shifted by half the size difference (assumes the same pixel
scale and a centred frame). This assumption is unverified and is declared in
docs/DEFINITION_OF_DONE.md.
"""
from pathlib import Path

import cv2
import numpy as np

PARAMS_PATH = Path(__file__).with_name("camera_params.npz")


def load_params(path=PARAMS_PATH):
    data = np.load(path)
    return data["camera_matrix"], data["dist"], tuple(int(v) for v in data["size"])


def undistort(image, params=None):
    camera_matrix, dist, size = params or load_params()
    height, width = image.shape[:2]
    if (width, height) != size:
        camera_matrix = camera_matrix.copy()
        camera_matrix[0, 2] += (width - size[0]) / 2
        camera_matrix[1, 2] += (height - size[1]) / 2
    return cv2.undistort(image, camera_matrix, dist)
