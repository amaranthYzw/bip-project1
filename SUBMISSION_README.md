# BIP Project 1 — Course Submission

This package implements non-deep-learning H&E cell-nucleus instance segmentation.
It is designed for the course's image-only evaluation interface.

## 1. Required entry point

Run exactly one command with two positional arguments:

```bash
python run_submission.py "tissue test" "liuyuanchao+output"
```

- Argument 1: directory containing input `.tif` / `.tiff` images.
- Argument 2: output directory. It is created automatically if it does not exist.
- Every image is processed automatically; no GUI, manual file selection, XML, or labels are required.

The paths may be absolute or relative and may contain spaces or Chinese characters.

## 2. Required outputs

For each input image `NAME.tif` or `NAME.tiff`, the program writes:

1. `NAME_labels.tif`: lossless, single-channel integer TIFF with the same height and width as the input. Label 0 is background; each nucleus has a distinct positive integer ID.
2. `NAME_features.csv`: one row per predicted nucleus, with the required columns:

```text
ID,CentroidX,CentroidY,Area,Perimeter,Circularity,Eccentricity,Solidity,AspectRatio
```

Coordinates use image pixel coordinates (1-based, matching MATLAB's region-property convention). Area and perimeter are in pixels. Circularity is calculated as `4*pi*Area/Perimeter^2`.

## 3. Environment

- Python 3.12 recommended.
- No deep-learning framework or pretrained model is used.
- No external dataset or network access is needed during inference.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## 4. Algorithm overview

The locked configuration in `configs/FINAL_LOCKED.json` runs the team's A–E traditional image-processing pipeline:

1. A — H&E stain representation using the hematoxylin channel.
2. B — adaptive local foreground segmentation (CBM with local support and small-component recovery).
3. C — image-only seed detection using smoothed distance-transform peaks.
4. D — marker-controlled watershed with the Path boundary-separation refinement.
5. E — density-aware instance refinement and size filtering.

All parameters are fixed in the submitted configuration. The inference program does not train a model.

## 5. Optional training-set self-check

The following utility is separate from the submission inference entry point. It reads XML only to evaluate predictions on the provided training images:

```bash
python scripts/evaluate_training.py \
  "Tissue Images" "Annotations" "training_output"
```

It writes per-image Dice, original AJI (not AJI+), and absolute nucleus-count error. XML rasterization in this Python utility can differ slightly at polygon boundaries from MATLAB `poly2mask`; the course staff's independent evaluator remains authoritative.

First generate predictions with the required entry point:

```bash
python run_submission.py "Tissue Images" "training_output"
```

## 6. Package contents

- `run_submission.py`: required two-argument entry point.
- `src/`: all algorithm and I/O source modules required at inference.
- `part_d_bonus/`: D-part boundary refinement implementation.
- `configs/FINAL_LOCKED.json`: fixed final inference parameters.
- `requirements.txt`: Python dependencies.
- `scripts/evaluate_training.py`: optional training-set evaluation utility.

No original training images, XML annotations, hidden-test files, or precomputed prediction labels are included.

## 7. Runtime

On the development Mac with Python 3.12, one representative image completed in approximately 0.54 seconds. The full 37-image course set completed in approximately 20.36 seconds (about 0.55 seconds per image). Runtime on the course staff's machine will vary with CPU, image size, and storage.
