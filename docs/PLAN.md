# Plan: Measure It (written before any code)

## Goal
Photograph a flat rigid item and report its width and height in mm, with a measured accuracy.

## Setup
- Phone camera (main 1x lens, focus/zoom/resolution locked), printed 7x9 inner-corner checkerboard (20 mm squares, A4) used for calibration and as the in-plane scale reference (see Plan change 3), ruler for ground truth.
- Laptop: Intel i5 8th gen, 16 GB RAM, no GPU, so everything is sized for CPU training.
- Object class: "flat rectangular item". 8 instances: Arduino board, HDD, bank card, and 5 cut green paper rectangles (about 4x4, 6x6, 5x12, 8x11, 10x10 cm). Chosen because they are flat, matte and differ in size, which gives 10+ instances for the accuracy table.

## Order and time budget (8 h)
| # | Stage | Time |
|---|-------|------|
| 1 | Commit this Plan, Definition of Done, split lists | 0.25 h |
| 2 | Calibration: 20+ board photos, OpenCV, save params, report reprojection error | 0.75 h |
| 3 | Photographs already taken: 72 images, 8 items; undistort | 1.25 h |
| 4 | Label in CVAT (one class: object, polygons) | 1.0 h |
| 5 | Train a segmentation model (runs in background while doing 6) | 1.0 h |
| 6 | Write the image-to-mm command | 0.75 h |
| 7 | Accuracy vs ruler on 10+ instances, raw vs undistorted comparison | 1.25 h |
| 8 | Refusal logic and thresholds, one breaking condition | 0.75 h |
| 9 | Objectives, Definition of Done evidence, README, Loom | 0.75 h |

Already decided to skip if time runs short: item 8 (breaking condition) and item 7 (speed target) go first. Items 1-5 are never skipped.

## Split rule (fixed before labelling or training)
Files are named `<item>_<NN>.jpg`, numbered in the order photographed. Within each item the last photo is test, the two before it are val, the rest are train. See `dataset/splits/`. 48 / 16 / 8 images (about 67 / 22 / 11 %), not exactly 70/20/10 because items have 7 to 10 photos. The test split is never used for training, tuning or checkpoint choice. Known limitation: the test images show the same physical items as train, in different poses, so they do not test unseen objects.

## Plan change (written before any photo was taken)
Only about 95 minutes remained at the start of data collection, so scope was cut from 11 items / 110 images to 7 items / 70 images (the required minimum). The accuracy table (item 5) will have fewer than 10 instances unless time allows, and this will be stated in the results. Split files were regenerated before any photo existed.

## Plan change 2 (after photographing, before any labelling or training)
The guide and the phone were never used, and the white SIM card holder was dropped because it was not visible against the printed board. The 7 items are now Arduino, HDD and 5 paper rectangles. Item names in the split files were regenerated (same rule: shots 01-07 train, 08-09 val, 10 test). The bank card is the reference object, so photos where it was the subject are not part of the dataset. Photos are on a checkerboard-pattern background, which makes segmentation harder; this is a known limitation.

## Plan change 3 (after photographing, before any labelling or training)
The photos were taken with the printed checkerboard as the background and with no bank card in the frame, so the bank card is not the reference. The checkerboard itself is the reference: it is rigid, flat, in the same plane as the object, and its squares (20 mm, to be re-measured with a ruler over several squares) are in every photo. The bank card photos are now a measured item. Items are now: Arduino, HDD, bank card, 5 paper rectangles (72 photos, 7 to 10 per item). Split files were regenerated from the actual counts. Cost: the object hides part of the board and the background is a high-contrast pattern, so segmentation is harder. Segmentation is now one class (object).

## Method
- Undistort every image with the saved camera matrix and distortion coefficients.
- Model: U-Net with a pretrained ResNet18 (ImageNet) encoder, trained on my own images at 384 px, 1 class (object). Chosen because it is small enough to train on CPU.
- Scale: pixels per square is estimated from checkerboard corners found outside the object mask, in x and y separately, then divided by the measured square size in mm. The object's width and height come from the mask's minimum-area rectangle. This is valid only when the object lies on the board plane, with the camera roughly face-on.
- Refusal: reject if no object is found, the board grid is not found, mask confidence is low, or the x and y pixel scales per square disagree (tilted plane).

## Ground-truth caveat
Current ruler readings are rounded to 0.5 cm (for example the bank card read 5 x 8 cm, whereas standard cards are about 5.4 x 8.56 cm). This puts about 5 mm of uncertainty on the reference and the ground truth. All accuracy results below that level are not interpretable until the items are re-measured in mm. If not re-measured, this limit is stated in the results.

## Decision record
- Approach taken: the printed checkerboard under the item is the scale reference (Plan change 3).
- Approach rejected: a bank card in the frame as the reference object (the original plan).
- Why: the photos were already taken on the checkerboard with no bank card in the frame.
- Cost: no second segmentation class or card-based scale; the item hides part of the board, the high-contrast background makes segmentation harder, and measurement is refused when too few board corners are found (2 of 8 test images, undistorted).

## Note 2026-11-30 (square size, ground truth, reported sides)
- Why: the board was measured with a ruler at 200 mm (10 squares) by 160 mm (8 squares), so the square size used is 20.0 mm.
- Ground truth so far covers Arduino (50x65 mm), HDD (79x125 mm) and bank card (50x80 mm), read to the nearest 0.5 cm or 1 mm. The paper rectangles have no readings yet and are excluded from error statistics until they do. Readings for items not in the dataset (guide, SIM card holder, phone) are not used.
- Width is reported as the shorter side of the item and height as the longer side.

## Note 2026-12-01 (corrections)
- The paper rectangles now have ground truth: nominal cut sizes converted from cm, not re-measured in mm. They are included in the error statistics. This replaces the statement in the 2026-11-30 note that they have no readings.
- Resolution was not constant in the dataset files: the photos are cropped (width 2191 to 4592 px, height 2982 to 6595 px), unlike the "resolution locked" statement in Setup.
- There are 8 items, and the test split has 8 images, so the test accuracy table has fewer than the 10 instances stated in Setup.
