#!/usr/bin/env python3
"""C: independent seed evaluation against XML-derived geometric reference centres.
Only the 37 course images are used. XML is used after prediction for scoring.
"""
import argparse, csv, json, sys
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.io import image_files, read_image, load_config
from src.preprocessing import preprocess
from src.foreground import segment_foreground
from src.seed_detection import detect_seeds
from src.evaluation import gtmap

from src.paths import IMAGE_DIR as IMG
from src.paths import ANNOTATION_DIR as ANN
FINAL = load_config(EVIDENCE / "configs/FINAL_LOCKED.json")

METHODS = [
    "C_fixed_peak",
    "C_smooth_075_d7",
    "C_FINAL_smooth_100_d7",
    "C_smooth_125_d7",
    "C_hmaxima",
    "C_adaptive_nms",
    "C_multiscale_log",
    "C_adaptive_policy",
]

def reference_centres(gt):
    """Return one geometric pseudo-centre and equivalent radius per visible GT label."""
    centres, radii, ids = [], [], []
    for gid in np.unique(gt):
        if gid <= 0:
            continue
        yy, xx = np.nonzero(gt == gid)
        if not len(yy):
            continue
        cy, cx = float(yy.mean()), float(xx.mean())
        iy, ix = int(round(cy)), int(round(cx))
        # Concave or irregular regions may have a centroid outside the polygon.
        if not (0 <= iy < gt.shape[0] and 0 <= ix < gt.shape[1] and gt[iy, ix] == gid):
            k = int(np.argmin((yy - cy)**2 + (xx - cx)**2))
            cy, cx = float(yy[k]), float(xx[k])
        area = float(len(yy))
        centres.append((cy, cx))
        radii.append(float(np.sqrt(area / np.pi)))
        ids.append(int(gid))
    return np.asarray(centres, float).reshape(-1, 2), np.asarray(radii, float), np.asarray(ids, int)

def match_centres(pred, centres, radii, radius_factor=0.5):
    if len(pred) == 0 or len(centres) == 0:
        return 0, len(pred), len(centres), [], []
    distances = cdist(pred.astype(float), centres.astype(float))
    thresholds = np.maximum(3.0, radius_factor * radii)
    normalized = distances / thresholds[None, :]
    cost = normalized.copy()
    cost[distances > thresholds[None, :]] = 1e6
    rr, cc = linear_sum_assignment(cost)
    valid = cost[rr, cc] < 1e6
    rr, cc = rr[valid], cc[valid]
    px = distances[rr, cc]
    nr = px / radii[cc]
    tp = len(rr)
    return tp, len(pred)-tp, len(centres)-tp, px.tolist(), nr.tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', default=str(EVIDENCE / 'outputs' / 'C'))
    args = ap.parse_args()
    files = image_files(IMG)
    if len(files) != 37:
        raise RuntimeError(f"Expected exactly 37 course images, got {len(files)}")
    cfgs = {name: load_config(EVIDENCE / "configs" / f"{name}.json")["seed_detection"]
            for name in METHODS}
    rows = []
    totals = {name: {"gt":0,"seeds":0,"hit":0,"tp":0,"fp":0,"fn":0,
                     "zero":0,"one":0,"multi":0,"bg":0,"px":[],"norm":[]}
              for name in METHODS}
    sensitivity = {name:{factor:{"tp":0,"fp":0,"fn":0} for factor in (0.5,0.75,1.0)}
                   for name in METHODS}

    for path in files:
        xml = ANN / f"{path.stem}.xml"
        if not xml.exists():
            raise FileNotFoundError(xml)
        image = read_image(path)
        features = preprocess(image, FINAL["preprocessing"])
        mask = segment_foreground(features, FINAL["foreground"])
        gt = gtmap(xml, image.shape[:2])
        centres, radii, ids = reference_centres(gt)
        pred_gt_ids = np.unique(gt[gt > 0])
        # The reference labels are exactly the non-overlapping rasterized XML instances.
        if len(centres) != len(pred_gt_ids):
            raise RuntimeError(f"Reference centre count mismatch for {path.stem}")

        for name in METHODS:
            markers = detect_seeds(features, mask, cfgs[name])
            pred = np.argwhere(markers > 0)
            inside_ids = gt[tuple(pred.T)] if len(pred) else np.zeros(0, int)
            counts = np.array([np.count_nonzero(inside_ids == gid) for gid in ids], int)
            hit = int(np.count_nonzero(counts > 0))
            zero = int(np.count_nonzero(counts == 0))
            one = int(np.count_nonzero(counts == 1))
            multi = int(np.count_nonzero(counts > 1))
            bg = int(np.count_nonzero(inside_ids == 0))
            tp, fp, fn, px, norm = match_centres(pred, centres, radii, 0.5)
            t = totals[name]
            t["gt"] += len(ids); t["seeds"] += len(pred); t["hit"] += hit
            t["tp"] += tp; t["fp"] += fp; t["fn"] += fn
            t["zero"] += zero; t["one"] += one; t["multi"] += multi; t["bg"] += bg
            t["px"].extend(px); t["norm"].extend(norm)
            for factor in (0.5,0.75,1.0):
                a,b,c,_,_ = match_centres(pred, centres, radii, factor)
                sensitivity[name][factor]["tp"] += a
                sensitivity[name][factor]["fp"] += b
                sensitivity[name][factor]["fn"] += c
            rows.append({
                "case":path.stem,"method":name,"gt_instances":len(ids),
                "pred_seeds":len(pred),"hit_instances":hit,
                "instance_hit_rate":hit/len(ids) if len(ids) else 1.0,
                "zero_seed":zero,"one_seed":one,"multi_seed":multi,
                "background_seeds":bg,"tp":tp,"fp":fp,"fn":fn,
                "seed_precision":tp/(tp+fp) if tp+fp else 1.0,
                "seed_recall":tp/(tp+fn) if tp+fn else 1.0,
                "seed_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0,
                "mean_localization_px":float(np.mean(px)) if px else "",
                "mean_localization_over_radius":float(np.mean(norm)) if norm else ""
            })

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"per_image.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for name,t in totals.items():
        tp,fp,fn=t["tp"],t["fp"],t["fn"]
        row={
            "method":name,"gt_instances":t["gt"],"pred_seeds":t["seeds"],
            "instance_hit_rate":t["hit"]/t["gt"] if t["gt"] else 1.0,
            "zero_seed_rate":t["zero"]/t["gt"] if t["gt"] else 0.0,
            "one_seed_rate":t["one"]/t["gt"] if t["gt"] else 0.0,
            "multi_seed_rate":t["multi"]/t["gt"] if t["gt"] else 0.0,
            "background_seeds":t["bg"],"tp":tp,"fp":fp,"fn":fn,
            "seed_precision":tp/(tp+fp) if tp+fp else 1.0,
            "seed_recall":tp/(tp+fn) if tp+fn else 1.0,
            "seed_f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.0,
            "mean_localization_px":mean(t["px"]) if t["px"] else "",
            "median_localization_px":float(np.median(t["px"])) if t["px"] else "",
            "mean_localization_over_radius":mean(t["norm"]) if t["norm"] else "",
        }
        for factor in (0.5,0.75,1.0):
            z=sensitivity[name][factor]; a,b,c=z["tp"],z["fp"],z["fn"]
            row[f"f1_radius_{factor}"]=2*a/(2*a+b+c) if 2*a+b+c else 1.0
        summary.append(row)
    summary.sort(key=lambda x:x["seed_f1"],reverse=True)
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    protocol={
        "dataset":"37 course images only",
        "fixed_input":"B final foreground mask generated once per image from FINAL_LOCKED.json",
        "prediction":"C sees only feature map, B mask and seed config; XML is used only after prediction",
        "pseudo_ground_truth":"one geometric centroid per visible XML instance; if rounded centroid falls outside a concave region, use nearest interior pixel",
        "matching":"one-to-one Hungarian matching; a pair is valid if distance <= max(3 px, 0.5 * equivalent_radius)",
        "instance_hit_rate":"GT instance is hit if at least one predicted seed falls inside its rasterized GT region",
        "localization_error":"mean Euclidean distance among matched pairs; also normalized by equivalent radius",
        "threshold_sensitivity":"F1 additionally reported for 0.75 and 1.0 equivalent-radius matching thresholds",
        "caveat":"The geometric reference centre is a pseudo-centre derived from the polygon, not a human-annotated biological nucleus centre."
    }
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding="utf-8")
    print((out/"summary.csv").read_text())

if __name__ == "__main__":
    main()
