"""Calibrate the camera from checkerboard photos and save the parameters.

Usage: python calibration/calibrate.py --square-mm 20.0
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PATTERNS = [(7, 9), (9, 7)]  # inner corners; the second covers a board turned 90 degrees
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)


def find_corners(gray):
    for pattern in PATTERNS:
        found, corners = cv2.findChessboardCorners(gray, pattern)
        if found:
            return pattern, cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
    return None, None


def board_points(pattern, square_mm):
    grid = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return grid * square_mm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="calibration/images")
    parser.add_argument("--square-mm", type=float, required=True, help="measured square size")
    parser.add_argument("--out", default="calibration/camera_params.npz")
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg"})
    images = {p: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in paths}
    size = Counter(img.shape[::-1] for img in images.values()).most_common(1)[0][0]

    object_points, image_points, used = [], [], []
    for path, gray in images.items():
        if gray.shape[::-1] != size:
            print(f"skipped {path.name}: size {gray.shape[::-1]} differs from {size}")
            continue
        pattern, corners = find_corners(gray)
        if pattern is None:
            print(f"skipped {path.name}: board not found")
            continue
        object_points.append(board_points(pattern, args.square_mm))
        image_points.append(corners)
        used.append(path.name)

    rms, camera_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, size, None, None)

    print(f"images found: {len(paths)}, used: {len(used)}, image size: {size}")
    print(f"RMS reprojection error: {rms:.4f} px")
    for name, obj, img, rvec, tvec in zip(used, object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist)
        error = np.sqrt(np.mean(np.sum((img.reshape(-1, 2) - projected.reshape(-1, 2)) ** 2, axis=1)))
        print(f"  {name}: {error:.4f} px")
    print("camera matrix:\n", camera_matrix)
    print("distortion (k1 k2 p1 p2 k3):", dist.ravel())

    np.savez(args.out, camera_matrix=camera_matrix, dist=dist, size=size,
             rms=rms, square_mm=args.square_mm, n_images=len(used))


if __name__ == "__main__":
    main()
