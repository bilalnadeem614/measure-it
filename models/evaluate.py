"""Evaluate the chosen checkpoint on the test split. Meant to be run once, after training.

Usage (from the repository root): python models/evaluate.py
"""
import sys
from pathlib import Path

import numpy as np

from dataset import load_pair, read_split
from model import MASK_THRESHOLD, load_model, predict

OUTPUT = Path(__file__).with_name("test_metrics.txt")
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def average_precision(scores, ious, threshold, n_truth):
    """COCO-style AP: 101-point interpolation of the precision-recall curve."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    hits = np.asarray(ious)[order] >= threshold
    true_positives = np.cumsum(hits)
    recall = true_positives / n_truth
    precision = true_positives / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    index = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0 for i in index]))


def main():
    if OUTPUT.exists():
        sys.exit(f"{OUTPUT} already exists: the test split is evaluated once")
    model = load_model()
    stems = read_split("test")
    lines, scores, ious = [], [], []
    true_positive = false_positive = false_negative = 0
    per_image_iou = []
    for stem in stems:
        image, mask = load_pair(stem)
        probability = predict(model, image)
        predicted = probability > MASK_THRESHOLD
        truth = mask.astype(bool)
        tp = int((predicted & truth).sum())
        fp = int((predicted & ~truth).sum())
        fn = int((~predicted & truth).sum())
        true_positive, false_positive, false_negative = (
            true_positive + tp, false_positive + fp, false_negative + fn)
        iou = tp / (tp + fp + fn)
        per_image_iou.append(iou)
        score = float(probability[predicted].mean()) if predicted.any() else None
        if score is not None:
            scores.append(score)
            ious.append(iou)
        lines.append(f"{stem}: IoU {iou:.4f} precision {tp / max(tp + fp, 1):.4f} "
                     f"recall {tp / (tp + fn):.4f} score {'none' if score is None else f'{score:.4f}'}")

    aps = [average_precision(scores, ious, t, len(stems)) if scores else 0.0
           for t in IOU_THRESHOLDS]
    lines += [
        f"test images: {len(stems)}",
        f"mean mask IoU: {np.mean(per_image_iou):.4f}",
        f"pixel precision: {true_positive / max(true_positive + false_positive, 1):.4f}",
        f"pixel recall: {true_positive / (true_positive + false_negative):.4f}",
        f"mAP@0.5: {aps[0]:.4f}",
        f"mAP@0.5:0.95: {np.mean(aps):.4f}",
        "AP per IoU threshold: " + " ".join(f"{t:.2f}={a:.4f}" for t, a in zip(IOU_THRESHOLDS, aps)),
    ]
    report = "\n".join(lines) + "\n"
    OUTPUT.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
