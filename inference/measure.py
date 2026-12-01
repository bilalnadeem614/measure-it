"""Measure the width and height in mm of a flat item lying on the printed checkerboard.

Usage (from the repository root):
    python inference/measure.py <image_path> [--no-undistort] [--out-dir DIR]
Width is the shorter side of the item and height the longer one.
Exit code 0 on success, 2 when the measurement is refused.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "calibration"), str(ROOT / "models")]
from model import MASK_THRESHOLD, load_model, predict  # noqa: E402
from undistort import PARAMS_PATH, undistort  # noqa: E402

MIN_AREA_FRACTION = 0.01      # smallest mask, as a fraction of the image, that counts as an object
MIN_CONFIDENCE = 0.95         # smallest mean foreground probability inside the mask
MIN_SPACINGS = 20             # fewest neighbouring-corner distances needed on each axis
MAX_SCALE_MISMATCH = 0.05     # largest relative x/y scale difference before "tilted plane"
DILATE_FRACTION = 0.03        # margin around the mask where corners are ignored (of image width)
CORNER_QUALITY = 0.2          # cv2.goodFeaturesToTrack quality level
CORNER_MIN_DISTANCE = 1 / 25  # minimum distance between corners (of image width)
MAX_NEIGHBOUR_SLOPE = 0.25    # how far off-axis a neighbouring corner may lie
EXIT_REFUSED = 2


class Refused(Exception):
    pass


def largest_component(binary):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    if count < 2:
        return np.zeros_like(binary, np.uint8)
    return (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


def neighbour_spacings(points, axis):
    """Distance from each corner to its nearest neighbour along the given axis."""
    spacings = []
    for point in points:
        delta = points - point
        along, across = delta[:, axis], np.abs(delta[:, 1 - axis])
        candidates = along[(along > 0) & (across < MAX_NEIGHBOUR_SLOPE * along)]
        if candidates.size:
            spacings.append(candidates.min())
    return spacings


def board_scale(gray, mask, square_mm):
    """Return (px per mm in x, px per mm in y) from board corners outside the object."""
    width = gray.shape[1]
    margin = max(int(width * DILATE_FRACTION), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * margin + 1, 2 * margin + 1))
    allowed = (cv2.dilate(mask, kernel) == 0).astype(np.uint8) * 255
    block = max(int(width / 300), 3)
    corners = cv2.goodFeaturesToTrack(gray, 500, CORNER_QUALITY, width * CORNER_MIN_DISTANCE,
                                      mask=allowed, blockSize=block)
    if corners is None:
        raise Refused("board scale not found: no corners outside the object")
    window = (block * 2, block * 2)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    points = cv2.cornerSubPix(gray, corners, window, (-1, -1), criteria).reshape(-1, 2)
    scales = []
    for axis, name in enumerate("xy"):
        spacings = neighbour_spacings(points, axis)
        if len(spacings) < MIN_SPACINGS:
            raise Refused(f"board scale not found: too few corners ({len(spacings)} "
                          f"spacings in {name}, need {MIN_SPACINGS})")
        scales.append(float(np.median(spacings)) / square_mm)
    return scales


def rectangle_sides_mm(mask, scale_x, scale_y):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    box = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
    sides = [np.hypot(edge[0] / scale_x, edge[1] / scale_y)
             for edge in (box[1] - box[0], box[2] - box[1])]
    return sorted(float(side) for side in sides), box


def measure(image, model, square_mm):
    """Return (result dict, mask, rectangle corners) or raise Refused."""
    probability = predict(model, image)
    mask = largest_component(probability > MASK_THRESHOLD)
    if mask.mean() < MIN_AREA_FRACTION:
        raise Refused("no object found: mask area below threshold")
    confidence = float(probability[mask > 0].mean())
    if confidence < MIN_CONFIDENCE:
        raise Refused(f"low confidence: {confidence:.3f} is below {MIN_CONFIDENCE}")
    scale_x, scale_y = board_scale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask, square_mm)
    mismatch = abs(scale_x - scale_y) / min(scale_x, scale_y)
    if mismatch > MAX_SCALE_MISMATCH:
        raise Refused(f"tilted plane: x and y scales differ by {mismatch:.1%}")
    (width_mm, height_mm), box = rectangle_sides_mm(mask, scale_x, scale_y)
    result = {"width_mm": round(width_mm, 2), "height_mm": round(height_mm, 2),
              "confidence": round(confidence, 4),
              "scale_px_per_mm_x": round(scale_x, 4), "scale_px_per_mm_y": round(scale_y, 4)}
    return result, mask, box


def draw_overlay(image, mask, box, result):
    overlay = image.copy()
    overlay[mask > 0] = (0.5 * overlay[mask > 0] + (0, 127, 0)).astype(np.uint8)
    thickness = max(image.shape[1] // 400, 1)
    cv2.polylines(overlay, [box.astype(np.int32)], True, (0, 0, 255), thickness)
    text = (f"{result['width_mm']:.1f} x {result['height_mm']:.1f} mm "
            f"conf {result['confidence']:.2f}")
    origin = (thickness * 5, image.shape[0] - thickness * 10)
    cv2.putText(overlay, text, origin, cv2.FONT_HERSHEY_SIMPLEX, image.shape[1] / 1200,
                (0, 0, 255), thickness * 2)
    return overlay


def run(path, model, square_mm, use_undistort, out_dir):
    """Measure one image file, save its overlay and JSON in out_dir, and return the result.

    A refusal is also saved as JSON before Refused is raised again.
    """
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"cannot read image: {path}")
    if use_undistort:
        image = undistort(image)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem if use_undistort else f"{path.stem}_raw"
    json_path = out_dir / f"{stem}.json"
    overlay_path = out_dir / f"{stem}_overlay.jpg"
    try:
        result, mask, box = measure(image, model, square_mm)
    except Refused as reason:
        overlay_path.unlink(missing_ok=True)
        json_path.write_text(json.dumps({"refused": str(reason)}) + "\n")
        raise
    cv2.imwrite(str(overlay_path), draw_overlay(image, mask, box, result))
    json_path.write_text(json.dumps(result) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=Path)
    parser.add_argument("--no-undistort", action="store_true", help="measure the raw image")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "inference" / "outputs")
    args = parser.parse_args()
    square_mm = float(np.load(PARAMS_PATH)["square_mm"])
    try:
        result = run(args.image_path, load_model(), square_mm, not args.no_undistort, args.out_dir)
    except Refused as reason:
        print(f"REFUSED: {reason}", file=sys.stderr)
        sys.exit(EXIT_REFUSED)
    except OSError as error:
        sys.exit(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
