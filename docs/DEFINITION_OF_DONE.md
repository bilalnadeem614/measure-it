# Definition of Done

Each box is ticked only with a number or a link beside it.

- [ ] Calibration: 20+ images, reprojection error reported, parameters saved to file and loaded by code. Evidence:
- [ ] Test split committed before training started. Commit link:
- [ ] Dataset: 70+ own images, undistorted, masks labelled. Evidence (count, tool):
- [ ] Segmentation model trained (non-YOLO, non-Roboflow); test metrics reported: mask IoU, mAP@0.5, mAP@0.5:0.95, precision, recall. Evidence:
- [ ] One command: new image in, mask overlay + width mm + height mm + confidence out; handles object-not-found and reference-not-found. Evidence:
- [ ] Accuracy table for 10+ instances with mean, median and worst case. Raw outputs saved at:
- [ ] Raw vs undistorted error compared on the same instances. Evidence:
- [ ] Objectives written (MO-1 accuracy, MO-2). Target met, or missed with the reason:
- [ ] Refusal threshold shown, with the number of refused images. Evidence:
- [ ] One breaking condition measured (if time allows). Evidence:
- [ ] Decision record completed in the Plan.
- [ ] Weights SHA-256 in README, seed and library versions pinned.
- [ ] Hardware, camera model and image resolution stated in the docs.
- [ ] Loom recorded (5 min or less), K1-K4 answered.
- [ ] Everything I did not finish is listed here:

## Notes on changes
- 2026-11-30: Known limitation (declared): the calibration photos and the dataset photos have different frame sizes. `calibration/undistort.py` shifts the principal point by half the size difference, which assumes the same pixel scale and a centred frame. Unverified.
