# Objectives

Every number below must be pasted from a real run on this machine. Results are taken from the saved output files; none are estimated.

## Hardware and capture setup
| Item | Value |
|------|-------|
| CPU / RAM / GPU | Intel i5 8th gen, 16 GB RAM, no GPU |
| Operating system | Fedora Linux 43 (Workstation Edition) |
| Camera | Samsung Galaxy A15; main 1x lens. focus and zoom locked |
| Calibration photos | 9:16 frame, 4592 x 8160 px (portrait) |
| Dataset photos | cropped, width 2191 to 4592 px, height 2982 to 6595 px (see Known limitation) |
| Python / library versions | see requirements.txt |
| Random seed | 42 |

## Calibration (item 1)
- Images found / used: 25 / 21 (board not found in 4). RMS reprojection error: 2.2637 px. Raw output: `calibration/calibration_report.txt`.
- Square size used: 20.0 mm (measured with a ruler; the board is 200 x 160 mm = 10 x 8 squares).
- Known limitation: the calibration frame (9:16) differs from the dataset photos (cropped, varying widths). `calibration/undistort.py` shifts the principal point by half the size difference, assuming the same pixel scale and a centred frame. This is unverified, so the undistortion result below is not proven.

## MO-1: measurement accuracy (required)
| Field | Entry |
|-------|-------|
| What is measured | Mean absolute error in mm of the width and height reported by `inference/measure.py`, against `measurement/ground_truth.csv` (ruler readings for Arduino, HDD and bank card; nominal cut sizes for the paper items). |
| How | `measurement/run_accuracy.py dataset/splits/test.txt` runs the measurement on every listed image and compares with `measurement/ground_truth.csv`. Every instance is listed, then mean, median and worst case. |
| Target | Mean absolute error of 2 mm or less (about 2 to 4 percent of an item of 5 to 12 cm), over the held-out test images. |
| Conditions | Phone camera held straight above the table, even indoor light, item lying on the printed checkerboard, same test images every run. |
| Not included | Images the system refuses (see MO-2 and the refusal table), and items whose true size was only measured to the nearest 5 mm (see Ground truth). |

Why 2 mm: the items are 4 to 15 cm and the use case is checking whether a flat part fits a given slot. Errors above about 2 to 3 percent would make that check unreliable. This is the target I think is useful, not the one I expect to reach. If it is missed, the reason is written here with the numbers.

Result, undistorted (`measurement/summary_test_undistorted.txt`):

```
test, undistorted: 8 images, measured 6, refused 2
  refused paper_5x12_10: board scale not found: too few corners (9 spacings in x, need 20)
  refused paper_10x10_08: board scale not found: too few corners (14 spacings in x, need 20)
  abs_error_mm: mean 3.72, median 2.85, worst 10.52
  error_pct: mean 5.23, median 3.56, worst 11.57
```

**Target missed**: mean absolute error 3.72 mm against a target of 2 mm or less (6 of 8 test images measured). Per-instance table: `measurement/accuracy_test_undistorted.csv`.

Why it was missed: errors were largest on the HDD, Arduino and bank card. Likely causes, not tested: item thickness above the board plane, ruler readings rounded to as coarse as 5 mm, and mask edges extending past the item.

## MO-2: segmentation quality
| Field | Entry |
|-------|-------|
| What is measured | Mask IoU on the test split. Also reported: precision, recall, mAP@0.5, mAP@0.5:0.95. |
| How | `models/evaluate.py`, run once after training, on `dataset/splits/test.txt` only. |
| Target | Mask IoU of 0.90 or more. |
| Conditions | 384 px input, CPU, fixed seed, checkpoint chosen by validation IoU only. |
| Not included | Items never seen in training (the test images show the same physical items in different poses). |

Result (`models/test_metrics.txt`):

```
arduino_10: IoU 0.8878 precision 0.9753 recall 0.9082 score 0.9755
hdd_10: IoU 0.9333 precision 0.9649 recall 0.9660 score 0.9844
bankcard_10: IoU 0.9621 precision 0.9721 recall 0.9894 score 0.9828
paper_4x4_07: IoU 0.8944 precision 0.8949 recall 0.9994 score 0.9759
paper_6x6_08: IoU 0.9603 precision 0.9662 recall 0.9937 score 0.9816
paper_5x12_10: IoU 0.9426 precision 0.9639 recall 0.9772 score 0.9865
paper_8x11_09: IoU 0.9848 precision 0.9875 recall 0.9973 score 0.9887
paper_10x10_08: IoU 0.9548 precision 0.9812 recall 0.9725 score 0.9893
test images: 8
mean mask IoU: 0.9400
pixel precision: 0.9711
pixel recall: 0.9784
mAP@0.5: 1.0000
mAP@0.5:0.95: 0.9175
AP per IoU threshold: 0.50=1.0000 0.55=1.0000 0.60=1.0000 0.65=1.0000 0.70=1.0000 0.75=1.0000 0.80=1.0000 0.85=1.0000 0.90=0.7525 0.95=0.4224
```

**Target met**: mean mask IoU 0.9400 against 0.90.

## Raw vs undistorted (item 6)
Same 6 test images measured in both runs (`measurement/comparison_test.csv`), width and height pooled:

| Run | Mean mm | Median mm | Worst mm | Mean % | Median % | Worst % |
|-----|---------|-----------|----------|--------|----------|---------|
| Undistorted | 3.72 | 2.85 | 10.52 | 5.23 | 3.56 | 11.57 |
| Raw | 3.76 | 2.95 | 10.40 | 5.34 | 3.69 | 10.77 |

Raw measured all 8 test images: mean 3.15 mm, median 1.80 mm, worst 10.40 mm.

The calibration limitation above applies to the undistorted run. On the same 6 images the means differ by 0.04 mm. These results do not show that undistortion helps or hurts, and the cause was not tested.

## Refusal behaviour (item 9)
Thresholds chosen on the validation images (named constants at the top of `inference/measure.py`):

| Constant | Value |
|----------|-------|
| `MIN_AREA_FRACTION` | 0.01 |
| `MIN_CONFIDENCE` | 0.95 |
| `MIN_SPACINGS` | 20 |
| `MAX_SCALE_MISMATCH` | 0.05 |

| Split, run | Refused | Images and reason |
|------------|---------|-------------------|
| Val, undistorted | 1 of 16 | `paper_8x11_08`: too few corners (2 spacings in x, need 20) |
| Val, raw | 0 of 16 | none |
| Test, undistorted | 2 of 8 | `paper_5x12_10`: too few corners (9 in x); `paper_10x10_08`: too few corners (14 in x) |
| Test, raw | 0 of 8 | none |

## Ground truth
My ruler readings were first taken to the nearest 0.5 cm. Any accuracy result below that resolution is not interpretable. The paper values are nominal cut sizes converted from cm, not re-measured in mm (`measurement/ground_truth_notes.txt`). Arduino, HDD and bank card were not re-measured: the values are the original readings.

Deviation from MO-1: its "Not included" row excludes items measured only to the nearest 5 mm, but the reported results include Arduino, HDD and bank card. The headline result is left unchanged. Breakdown made after seeing the results, from the test tables (mean absolute error):

| Run | Arduino, HDD, bank card | Paper items (nominal sizes) | All |
|-----|-------------------------|-----------------------------|-----|
| Undistorted | 5.86 mm (3 images) | 1.58 mm (3 images) | 3.72 mm (6 images) |
| Raw | 6.06 mm (3 images) | 1.40 mm (5 images) | 3.15 mm (8 images) |

## Not reached
- Speed target: not done.
- Breaking condition: not measured.
- Accuracy table with 10+ instances: the test split gives 8 images (6 measured undistorted, 8 raw). Not extended because of time.
