# Definition of Done

Each box is ticked only with a number or a link beside it.

- [x] Calibration: 20+ images, reprojection error reported, parameters saved to file and loaded by code. Evidence: 21 of 25 used, RMS 2.2637 px (`calibration/calibration_report.txt`), `calibration/camera_params.npz` loaded by `calibration/undistort.py`.
- [x] Test split committed before training started. Commit link: `00115ec` (2026-11-30).
- [x] Dataset: 70+ own images, undistorted, masks labelled. Evidence (count, tool): 72 images, 72 masks, polygons in CVAT.
- [x] Segmentation model trained (non-YOLO, non-Roboflow); test metrics reported: mask IoU, mAP@0.5, mAP@0.5:0.95, precision, recall. Evidence: U-Net ResNet18; IoU 0.9400, mAP@0.5 1.0000, mAP@0.5:0.95 0.9175, precision 0.9711, recall 0.9784 (`models/test_metrics.txt`).
- [x] One command: new image in, mask overlay + width mm + height mm + confidence out; handles object-not-found and reference-not-found. Evidence: `python inference/measure.py <image>`; refusals exit with code 2 (`inference/measure.py`).
- [ ] Accuracy table for 10+ instances with mean, median and worst case. Raw outputs saved at: `measurement/`. Not met on the test split: 8 test images, 6 measured undistorted, 8 raw. Reason: time.
- [x] Raw vs undistorted error compared on the same instances. Evidence: 6 images, mean 3.72 mm undistorted, 3.76 mm raw (`measurement/comparison_test.csv`).
- [x] Objectives written (MO-1 accuracy, MO-2). Target met, or missed with the reason: MO-1 missed (3.72 mm, target 2 mm; reason, untested, in `OBJECTIVES.md`). MO-2 met (IoU 0.9400, target 0.90).
- [x] Refusal threshold shown, with the number of refused images. Evidence: `OBJECTIVES.md`; test undistorted 2 of 8 refused, raw 0 of 8.
- [ ] One breaking condition measured (if time allows). Evidence:
- [x] Decision record completed in the Plan. Evidence: `docs/PLAN.md`, Decision record.
- [x] Weights SHA-256 in README, seed and library versions pinned. Evidence: `README.md`, seed 42, `requirements.txt`.
- [x] Hardware, camera model and image resolution stated in the docs. Evidence: `OBJECTIVES.md`.
- [ ] Loom recorded (5 min or less), K1-K4 answered. Loom sent by email, not linked here because the repository is public.
- [x] Everything I did not finish is listed here: speed target, breaking condition, accuracy table with 10+ test instances.

## Notes on changes
- 2026-11-30: Known limitation (declared): the calibration photos and the dataset photos have different frame sizes. `calibration/undistort.py` shifts the principal point by half the size difference, which assumes the same pixel scale and a centred frame. Unverified.
