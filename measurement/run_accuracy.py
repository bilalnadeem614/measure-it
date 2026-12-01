"""Measure a list of images and compare the sizes with the ruler ground truth.

Usage (from the repository root):
    python measurement/run_accuracy.py dataset/splits/val.txt [--no-undistort]

The list file holds one image name per line, looked up in dataset/images. Once both the
undistorted and the raw run of a list exist, a side-by-side comparison CSV is written too.
Items without ground truth are listed in the table but excluded from the error statistics.
"""
import argparse
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from measure import PARAMS_PATH, Refused, load_model, run  # noqa: E402

HERE = ROOT / "measurement"
IMAGES = ROOT / "dataset" / "images"
VARIANTS = ("undistorted", "raw")
SIDES = ("width", "height")
ERRORS = ("abs_error_mm", "error_pct")
VALUES = [f"{side}_{kind}" for side in SIDES for kind in ("measured_mm",) + ERRORS]
COLUMNS = ["image", "item", "status", "reason", "confidence",
           "scale_px_per_mm_x", "scale_px_per_mm_y"] + [
    f"{side}_{kind}" for side in SIDES for kind in ("truth_mm", "measured_mm") + ERRORS]


def read_ground_truth():
    with open(HERE / "ground_truth.csv") as file:
        return {row["item"]: (float(row["width_mm"]), float(row["height_mm"]))
                for row in csv.DictReader(file) if row["width_mm"] and row["height_mm"]}


def score_image(path, truth, model, square_mm, use_undistort, out_dir):
    item = path.stem.rsplit("_", 1)[0]
    row = {"image": path.stem, "item": item}
    try:
        result = run(path, model, square_mm, use_undistort, out_dir)
    except Refused as reason:
        return row | {"status": "refused", "reason": str(reason)}
    row |= {"status": "measured" if item in truth else "no ground truth",
            "confidence": result["confidence"],
            "scale_px_per_mm_x": result["scale_px_per_mm_x"],
            "scale_px_per_mm_y": result["scale_px_per_mm_y"]}
    for index, side in enumerate(SIDES):
        measured = result[f"{side}_mm"]
        row[f"{side}_measured_mm"] = measured
        if item in truth:
            expected = truth[item][index]
            error = abs(measured - expected)
            row |= {f"{side}_truth_mm": expected,
                    f"{side}_abs_error_mm": round(error, 2),
                    f"{side}_error_pct": round(100 * error / expected, 2)}
    return row


def summarise(label, rows):
    """Counts, refusal reasons, and mean, median and worst error over both sides."""
    status = Counter(row["status"] for row in rows)
    lines = [f"{label}: {len(rows)} images, "
             + ", ".join(f"{name} {count}" for name, count in status.items())]
    lines += [f"  refused {row['image']}: {row['reason']}"
              for row in rows if row["status"] == "refused"]
    for kind in ERRORS:
        errors = [float(row[f"{side}_{kind}"]) for row in rows for side in SIDES
                  if row.get(f"{side}_{kind}")]
        if errors:
            lines.append(f"  {kind}: mean {statistics.mean(errors):.2f}, "
                         f"median {statistics.median(errors):.2f}, worst {max(errors):.2f}")
        else:
            lines.append(f"  {kind}: no scored measurements")
    return lines


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def compare(name):
    """Write both variants side by side and summarise the images measured in both."""
    tables = {v: {row["image"]: row for row in read_csv(HERE / f"accuracy_{name}_{v}.csv")}
              for v in VARIANTS}
    stems = list(tables["undistorted"])
    if set(stems) != set(tables["raw"]):
        sys.exit(f"the two {name} runs cover different images: rerun both")
    compared = ["status", "reason"] + VALUES
    rows = [{"image": stem} | {f"{v}_{c}": tables[v][stem][c] for c in compared for v in VARIANTS}
            for stem in stems]
    write_csv(HERE / f"comparison_{name}.csv",
              ["image"] + [f"{v}_{c}" for c in compared for v in VARIANTS], rows)
    shared = [stem for stem in stems
              if all(tables[v][stem]["status"] == "measured" for v in VARIANTS)]
    lines = []
    for variant in VARIANTS:
        lines += summarise(f"same instances, {variant}", [tables[variant][s] for s in shared])
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_list", type=Path)
    parser.add_argument("--no-undistort", action="store_true", help="measure the raw images")
    args = parser.parse_args()
    name = args.image_list.stem
    variant = "raw" if args.no_undistort else "undistorted"
    paths = [IMAGES / line for line in args.image_list.read_text().split()]
    truth = read_ground_truth()
    model = load_model()
    square_mm = float(np.load(PARAMS_PATH)["square_mm"])
    out_dir = HERE / "raw_outputs" / name
    rows = []
    for path in paths:
        rows.append(score_image(path, truth, model, square_mm, not args.no_undistort, out_dir))
        print(path.stem, rows[-1]["status"], flush=True)
    write_csv(HERE / f"accuracy_{name}_{variant}.csv", COLUMNS, rows)
    lines = summarise(f"{name}, {variant}", rows)
    if all((HERE / f"accuracy_{name}_{v}.csv").exists() for v in VARIANTS):
        lines += compare(name)
    summary = "\n".join(lines) + "\n"
    (HERE / f"summary_{name}_{variant}.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
