#!/usr/bin/env python3
"""Optional training-set evaluation for predictions already written by run_submission.

This script reads XML annotations only for local training evaluation.
It is not imported or called by run_submission.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tifffile

from src.evaluation import gtmap, metrics
from src.io import image_files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved instance-label TIFFs against training XML annotations."
    )
    parser.add_argument("imageDir", help="Training TIFF image directory")
    parser.add_argument("annotationDir", help="Training XML annotation directory")
    parser.add_argument("predictionDir", help="Directory containing *_labels.tif")
    parser.add_argument("reportDir", nargs="?", default=None, help="Report directory (default: predictionDir)")
    args = parser.parse_args()

    image_dir = Path(args.imageDir).expanduser()
    annotation_dir = Path(args.annotationDir).expanduser()
    prediction_dir = Path(args.predictionDir).expanduser()
    report_dir = Path(args.reportDir).expanduser() if args.reportDir else prediction_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for image_path in image_files(image_dir):
        stem = image_path.stem
        xml_path = annotation_dir / f"{stem}.xml"
        label_path = prediction_dir / f"{stem}_labels.tif"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing training annotation: {xml_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing prediction label map: {label_path}")

        prediction = np.asarray(tifffile.imread(label_path))
        if prediction.ndim != 2 or not np.issubdtype(prediction.dtype, np.integer):
            raise ValueError(f"{label_path.name} must be a single-channel integer TIFF")
        if np.any(prediction < 0):
            raise ValueError(f"{label_path.name} contains negative labels")

        ground_truth = gtmap(xml_path, prediction.shape)
        score = metrics(ground_truth, prediction)
        rows.append({
            "Image": image_path.name,
            "GTCount": score["gt_count"],
            "PredCount": score["pred_count"],
            "CountError": score["count_error"],
            "ForegroundDice": score["dice"],
            "AJI": score["aji"],
        })

    if not rows:
        raise RuntimeError(f"No TIFF images found in {image_dir}")

    per_image_path = report_dir / "training_metrics_per_image.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "Images": len(rows),
        "MeanForegroundDice": mean(row["ForegroundDice"] for row in rows),
        "MeanAJI": mean(row["AJI"] for row in rows),
        "MeanAbsoluteCountError": mean(row["CountError"] for row in rows),
        "MetricNote": (
            "Original AJI (not AJI+). XML rasterization uses scikit-image polygon filling; "
            "minor boundary differences from MATLAB poly2mask may occur. "
            "This script is for local training-set diagnostics only."
        ),
    }
    (report_dir / "training_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
