"""Undistort every renamed photo in dataset/images into dataset/undistorted.

Usage (from the repository root): python dataset/undistort_dataset.py
"""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "calibration"))
from undistort import load_params, undistort  # noqa: E402

SOURCE = ROOT / "dataset" / "images"
TARGET = ROOT / "dataset" / "undistorted"


def main():
    params = load_params()
    TARGET.mkdir(exist_ok=True)
    paths = sorted(SOURCE.glob("*.jpg"))
    for path in paths:
        cv2.imwrite(str(TARGET / path.name), undistort(cv2.imread(str(path)), params))
    print(f"undistorted {len(paths)} images into {TARGET}")


if __name__ == "__main__":
    main()
