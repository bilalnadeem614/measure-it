"""Convert a CVAT COCO 1.0 export (polygons) into one binary PNG mask per image.

Usage (from the repository root):
    python dataset/make_masks.py dataset/annotations/instances_default.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MASK_DIR = Path(__file__).resolve().parent / "masks"


def main(annotation_path):
    data = json.loads(Path(annotation_path).read_text())
    if "images" not in data or "annotations" not in data:
        sys.exit("Not a COCO file: expected 'images' and 'annotations'. Export from CVAT as 'COCO 1.0'.")

    images = {image["id"]: image for image in data["images"]}
    masks = {image_id: np.zeros((image["height"], image["width"]), np.uint8)
             for image_id, image in images.items()}

    for annotation in data["annotations"]:
        segmentation = annotation["segmentation"]
        if not isinstance(segmentation, list):
            sys.exit("Found a non-polygon (RLE) annotation. Draw outlines with the polygon tool.")
        for polygon in segmentation:
            points = np.array(polygon, np.float64).reshape(-1, 2).round().astype(np.int32)
            cv2.fillPoly(masks[annotation["image_id"]], [points], 255)

    MASK_DIR.mkdir(exist_ok=True)
    empty = []
    for image_id, image in images.items():
        name = Path(image["file_name"]).stem
        if not masks[image_id].any():
            empty.append(name)
        cv2.imwrite(str(MASK_DIR / f"{name}.png"), masks[image_id])

    print(f"wrote {len(images)} masks to {MASK_DIR}")
    if empty:
        print(f"WARNING: {len(empty)} images have an empty mask: {', '.join(sorted(empty))}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
