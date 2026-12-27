#!/usr/bin/env python3
"""Course submission entrypoint: image directory -> instance labels + morphology CSV.

Usage:
    python run_submission.py INPUT_DIR OUTPUT_DIR

This inference entrypoint reads TIFF images only. It never loads XML annotations,
ground-truth labels, training predictions, or any external dataset.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.io import image_files, load_config, read_image, save_labels, write_csv
from src.morphology import extract_features, FIELDS
from src.pipeline import predict


CONFIG_PATH = ROOT / "configs" / "FINAL_LOCKED.json"


def compact_instance_ids(labels: np.ndarray) -> np.ndarray:
    """Ensure IDs are compact positive integers, preserving 0 as background."""
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"Expected a 2-D label map, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Expected integer labels, got dtype {labels.dtype}")
    if np.any(labels < 0):
        raise ValueError("Instance labels must be nonnegative")

    values, inverse = np.unique(labels, return_inverse=True)
    if values.size == 0:
        return np.zeros(labels.shape, dtype=np.uint16)

    offset = 0 if values[0] == 0 else 1
    compact = (inverse.reshape(labels.shape) + offset)
    if compact.max(initial=0) > np.iinfo(np.uint32).max:
        raise OverflowError("Too many instances for an unsigned 32-bit TIFF label map")
    return compact.astype(np.uint16 if compact.max(initial=0) <= 65535 else np.uint32)


def run(input_dir: str | Path, output_dir: str | Path) -> None:
    input_path = Path(input_dir).expanduser()
    output_path = Path(output_dir).expanduser()

    if not input_path.exists() or not input_path.is_dir():
        raise NotADirectoryError(f"Input image directory does not exist: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output directories must be different")

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Missing locked inference config: {CONFIG_PATH}")

    images = image_files(input_path)
    config = load_config(CONFIG_PATH)
    output_path.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(4)
    total_start = time.perf_counter()

    for index, image_path in enumerate(images, start=1):
        image = read_image(image_path)
        labels = compact_instance_ids(predict(image, config))

        if labels.shape != image.shape[:2]:
            raise RuntimeError(
                f"{image_path.name}: output shape {labels.shape} "
                f"does not match input image shape {image.shape[:2]}"
            )

        label_path = output_path / f"{image_path.stem}_labels.tif"
        feature_path = output_path / f"{image_path.stem}_features.csv"

        save_labels(label_path, labels)
        features = extract_features(labels)
        write_csv(feature_path, features, FIELDS)

        print(
            f"[{index}/{len(images)}] {image_path.name}: "
            f"{int(labels.max())} instances -> "
            f"{label_path.name}, {feature_path.name}",
            flush=True,
        )

    elapsed = time.perf_counter() - total_start
    print(
        f"Completed {len(images)} image(s) in {elapsed:.2f}s "
        f"({elapsed / len(images):.3f}s/image).",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segment H&E nuclei and export instance labels and morphology features."
    )
    parser.add_argument("inputDir", help="Directory containing .tif/.tiff images")
    parser.add_argument("outputDir", help="Directory for *_labels.tif and *_features.csv")
    args = parser.parse_args()
    run(args.inputDir, args.outputDir)


if __name__ == "__main__":
    main()
