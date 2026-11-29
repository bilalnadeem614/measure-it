# Plan: Measure It (written before any code)

## Goal
Photograph a flat rigid item and report its width and height in mm, with a measured accuracy.

## Setup
- Phone camera (main 1x lens, focus/zoom/resolution locked), printed 7x9 inner-corner checkerboard (20 mm squares, A4), bank card as reference object, ruler for ground truth.
- Laptop: Intel i5 8th gen, 16 GB RAM, no GPU, so everything is sized for CPU training.
- Object class: "flat rectangular item". 7 instances: Arduino board, guide booklet, SIM card holder, HDD, spare phone, 2 cut green paper rectangles. Chosen because they are flat, matte and differ in size, which gives 10+ instances for the accuracy table.

## Order and time budget (8 h)
| # | Stage | Time |
|---|-------|------|
| 1 | Commit this Plan, Definition of Done, split lists | 0.25 h |
| 2 | Calibration: 20+ board photos, OpenCV, save params, report reprojection error | 0.75 h |
| 3 | Photograph 70 images (10 per item, 7 items), undistort | 1.25 h |
| 4 | Label in CVAT (object + reference card masks) | 1.0 h |
| 5 | Train a segmentation model (runs in background while doing 6) | 1.0 h |
| 6 | Write the image-to-mm command | 0.75 h |
| 7 | Accuracy vs ruler on 10+ instances, raw vs undistorted comparison | 1.25 h |
| 8 | Refusal logic and thresholds, one breaking condition | 0.75 h |
| 9 | Objectives, Definition of Done evidence, README, Loom | 0.75 h |

Already decided to skip if time runs short: item 8 (breaking condition) and item 7 (speed target) go first. Items 1-5 are never skipped.

## Split rule (fixed now, before any photo is taken)
Files are named `<item>_<shot>.jpg`. Shots 01-07 train, 08-09 val, 10 test. See `dataset/splits/`. 49 / 14 / 7 images. The test split is never used for training, tuning or checkpoint choice. Known limitation: the test images show the same physical items as train, in different poses, so they do not test unseen objects.

## Plan change (written before any photo was taken)
Only about 95 minutes remained at the start of data collection, so scope was cut from 11 items / 110 images to 7 items / 70 images (the required minimum). The accuracy table (item 5) will have fewer than 10 instances unless time allows, and this will be stated in the results. Split files were regenerated before any photo existed.

## Method
- Undistort every image with the saved camera matrix and distortion coefficients.
- Model: U-Net with a pretrained ResNet18 (ImageNet) encoder, trained on my own images at 384 px, 2 classes (object, reference card). Chosen because it is small enough to train on CPU.
- Scale: the card's mask gives a pixels-per-mm value from its minimum-area rectangle and known size. The object's width and height come from the mask's minimum-area rectangle. This is valid only when the object and card lie in the same plane, with the camera roughly face-on.
- Refusal: reject if the object or card is missing, mask confidence is low, or the card's x and y pixel scales disagree (tilted plane).

## Ground-truth caveat
Current ruler readings are rounded to 0.5 cm (card 5 x 8 cm, whereas standard cards are about 5.4 x 8.56 cm). This puts about 5 mm of uncertainty on the reference and the ground truth. All accuracy results below that level are not interpretable until the items are re-measured in mm. If not re-measured, this limit is stated in the results.

## Decision record
(To be completed at the end: approach taken, approach rejected, cost of rejecting.)
