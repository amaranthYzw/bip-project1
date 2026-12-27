#!/usr/bin/env python3
"""A/B foreground-route comparison on the 37 course images only."""
import argparse, csv, json, sys
from pathlib import Path
from statistics import mean
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.io import image_files, read_image, load_config
from src.preprocessing import preprocess
from src.foreground import segment_foreground
from src.evaluation import gtmap

from src.paths import IMAGE_DIR as IMG
from src.paths import ANNOTATION_DIR as ANN
FINAL = load_config(EVIDENCE / "configs/FINAL_LOCKED.json")

def global_mask(features, method):
    cfg = FINAL["foreground"]
    x = filters.gaussian(np.asarray(features, dtype=np.float64),
                         sigma=cfg["sigma"], preserve_range=True)
    high = np.percentile(x, cfg["clip_percentile"])
    if high > x.min():
        x = np.minimum(x, high)
    if method == "Otsu":
        threshold = filters.threshold_otsu(x)
    elif method == "Yen":
        threshold = filters.threshold_yen(x)
    elif method == "Li":
        threshold = filters.threshold_li(x)
    else:
        raise ValueError(method)
    mask = x > threshold
    mask = morphology.opening(mask, morphology.disk(cfg["opening_radius"]))
    mask = ndi.binary_fill_holes(mask)
    if not mask.any():
        return mask.astype(bool)
    # Same scale-adaptive component-area filter as the final B route;
    # no local CBM or DoG rescue is used in the global-threshold route.
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    radius = np.percentile(dist[mask], cfg["distance_percentile"])
    minimum = int(np.clip(cfg["area_factor"] * radius**2,
                          cfg["min_component_area"], cfg["area_cap"]))
    labels, _ = ndi.label(mask)
    counts = np.bincount(labels.ravel())
    keep = counts >= minimum
    keep[0] = False
    return keep[labels]

def score(gt, pred):
    gt = np.asarray(gt, bool); pred = np.asarray(pred, bool)
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    den = 2*tp + fp + fn
    return {
        "dice": 2*tp/den if den else 1.0,
        "iou": tp/(tp+fp+fn) if tp+fp+fn else 1.0,
        "precision": tp/(tp+fp) if tp+fp else float(not gt.any()),
        "recall": tp/(tp+fn) if tp+fn else float(not pred.any()),
        "tp": tp, "fp": fp, "fn": fn,
        "gt_pixels": int(gt.sum()), "pred_pixels": int(pred.sum())
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default=str(EVIDENCE / 'outputs' / 'AB'))
    args = ap.parse_args()
    files = image_files(IMG)
    if len(files) != 37:
        raise RuntimeError(f"Expected exactly 37 course images, got {len(files)}")
    variants = {}
    variants["A_Otsu"] = ("global", "Otsu")
    variants["A_Yen"] = ("global", "Yen")
    variants["A_Li"] = ("global", "Li")

    fixed = json.loads(json.dumps(FINAL["foreground"]))
    fixed.pop("cbm", None)
    fixed["window"] = 50
    fixed["local_weight"] = 0.6
    fixed["std_offset"] = 0.3
    variants["B_fixed_window50"] = ("segment", fixed)

    no_rescue = json.loads(json.dumps(FINAL["foreground"]))
    no_rescue.pop("rescue", None)
    variants["B_CBM_no_rescue"] = ("segment", no_rescue)

    for weight in (0.4, 0.6, 0.8):
        c = json.loads(json.dumps(FINAL["foreground"]))
        c["local_weight"] = weight
        variants[f"B_CBM_weight_{weight:.1f}"] = ("segment", c)
    for offset in (0.2, 0.3, 0.4):
        c = json.loads(json.dumps(FINAL["foreground"]))
        c["std_offset"] = offset
        variants[f"B_CBM_offset_{offset:.1f}"] = ("segment", c)

    rows = []
    sums = {name: [] for name in variants}
    for path in files:
        xml = ANN / f"{path.stem}.xml"
        if not xml.exists():
            raise FileNotFoundError(xml)
        image = read_image(path)
        features = preprocess(image, FINAL["preprocessing"])
        gt = gtmap(xml, image.shape[:2]) > 0
        for name, (kind, spec) in variants.items():
            if kind == "global":
                pred = global_mask(features, spec)
            else:
                pred = segment_foreground(features, spec)
            m = score(gt, pred)
            rows.append({"case": path.stem, "method": name, **m})
            sums[name].append(m)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = []
    for name, items in sums.items():
        row = {"method": name, "images": len(items)}
        for key in ("dice", "iou", "precision", "recall"):
            row[f"macro_{key}"] = mean(x[key] for x in items)
        tp = sum(x["tp"] for x in items)
        fp = sum(x["fp"] for x in items)
        fn = sum(x["fn"] for x in items)
        row["pooled_dice"] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0
        row["pooled_precision"] = tp/(tp+fp) if tp+fp else 1.0
        row["pooled_recall"] = tp/(tp+fn) if tp+fn else 1.0
        row["mean_pred_pixels"] = mean(x["pred_pixels"] for x in items)
        row["mean_gt_pixels"] = mean(x["gt_pixels"] for x in items)
        summary.append(row)
    summary.sort(key=lambda x: x["macro_dice"], reverse=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    (out / "protocol.json").write_text(json.dumps({
        "dataset": "37 course images only",
        "ground_truth": "union of XML Region polygons using the same rasterization as joint_workspace/src/evaluation.py",
        "prediction": "uses image and configuration only; XML is read only after prediction for scoring",
        "global_thresholds": ["Otsu", "Yen", "Li"],
        "shared_cleanup": "Gaussian sigma, percentile clipping, opening, hole filling and scale-adaptive minimum component area",
        "local_candidates": list(variants),
        "final_B": FINAL["foreground"]
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print((out / "summary.csv").read_text())

if __name__ == "__main__":
    main()
