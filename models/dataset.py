"""Pair each undistorted image with its binary mask and read the split lists.

Masks are written to dataset/masks by dataset/make_masks.py.
Every non-black mask pixel is foreground ("object").
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "dataset" / "undistorted"
MASKS = ROOT / "dataset" / "masks"
SPLITS = ROOT / "dataset" / "splits"
# Temporary: mask is being fixed. Empty this set once it is, before test evaluation.
EXCLUDED = {"paper_8x11_09"}


def read_split(name):
    lines = (SPLITS / f"{name}.txt").read_text().split()
    return [stem for stem in (Path(line).stem for line in lines) if stem not in EXCLUDED]


def load_pair(stem):
    image = cv2.imread(str(IMAGES / f"{stem}.jpg"))
    mask = cv2.imread(str(MASKS / f"{stem}.png"))
    if image is None or mask is None:
        raise FileNotFoundError(f"missing image or mask for {stem}")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"{stem}: image {image.shape[:2]} and mask {mask.shape[:2]} differ")
    binary = mask.any(axis=2).astype(np.uint8)
    if not binary.any():
        raise ValueError(f"{stem}: mask is empty")
    return image, binary


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        stems = read_split(split)
        fractions = [load_pair(stem)[1].mean() for stem in stems]
        print(f"{split}: {len(stems)} pairs, foreground fraction "
              f"min {min(fractions):.4f} max {max(fractions):.4f}")
