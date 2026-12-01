# Measure It: segment a flat item and report its size in mm

Photograph a flat item on a printed checkerboard, and the system reports its width and height in millimetres, or refuses when it cannot trust the result.

## Hardware
Intel i5 8th gen, 16 GB RAM, no GPU. OS: Fedora Linux 43 (Workstation Edition). Camera: Samsung Galaxy A15.

## Dataset
- Object: flat rectangular items (Arduino board, HDD, bank card, 5 cut paper rectangles).
- 72 images taken by me, labelled in CVAT (one polygon per image).
- Split: 48 train, 16 val, 8 test, fixed in `dataset/splits/`.
- Scale reference: the printed checkerboard (20 mm squares) in the same plane as the item.
- The bank card photos are not blurred. The photographed side has no card number; the cardholder name is visible.

## Setup
```
pip install -r requirements.txt
```

## Run each stage (from the repository root)
```
python calibration/calibrate.py --square-mm 20.0
python dataset/undistort_dataset.py
python dataset/make_masks.py dataset/annotations/instances_default.json
python models/train.py
python models/evaluate.py   # runs once: refuses if models/test_metrics.txt exists
python inference/measure.py path/to/image.jpg
python measurement/run_accuracy.py dataset/splits/test.txt
python measurement/run_accuracy.py dataset/splits/test.txt --no-undistort
```


## Model weights
`models/best.pt`, SHA-256: `49dde919293eb4c284bb25c1568dcce04a342d5d2c7f23c610b94f637c383fbe` (also in `models/weights.sha256`).

## Documents
`docs/PLAN.md`, `OBJECTIVES.md`, `docs/DEFINITION_OF_DONE.md`.
