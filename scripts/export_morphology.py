#!/usr/bin/env python3
"""Validate final instance labels and export required per-nucleus morphology tables."""
import csv, json, sys
from pathlib import Path
from statistics import mean, median
import numpy as np

BASE=Path(__file__).resolve().parents[1]
EVIDENCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from src.io import image_files, read_image, load_config
from src.pipeline import predict
from src.evaluation import gtmap
from src.morphology import extract_features, FIELDS

from src.paths import IMAGE_DIR as IMG
from src.paths import ANNOTATION_DIR as ANN
FINAL=load_config(EVIDENCE/"configs/FINAL_LOCKED.json")
FEATURES=EVIDENCE/"outputs"/"morphology_features"
FEATURES.mkdir(parents=True,exist_ok=True)
NUMERIC=["Area","Perimeter","Circularity","Eccentricity","Solidity","AspectRatio"]

def greedy_iou_matches(gt,pred,threshold=0.5):
    valid=(gt>0)&(pred>0)
    if not valid.any(): return []
    pairs,inter=np.unique(np.stack([gt[valid],pred[valid]],axis=1),axis=0,return_counts=True)
    ga=np.bincount(gt.ravel()); pa=np.bincount(pred.ravel())
    records=[]
    for (g,p),n in zip(pairs,inter):
        union=ga[g]+pa[p]-n
        iou=float(n/union) if union else 0.0
        if iou>=threshold: records.append((iou,int(g),int(p)))
    records.sort(reverse=True)
    used_g=set(); used_p=set(); out=[]
    for iou,g,p in records:
        if g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p); out.append((g,p,iou))
    return out

def write_csv(path,rows,fields):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    files=image_files(IMG)
    if len(files)!=37: raise RuntimeError(f"Expected 37 course images, got {len(files)}")
    per_image=[]; feature_rows=[]; matched_rows=[]
    for image_path in files:
        stem=image_path.stem
        image=read_image(image_path)
        pred=predict(image, FINAL).astype(np.int32)
        xml=ANN/f"{stem}.xml"
        gt=gtmap(xml,pred.shape)
        if pred.ndim!=2 or not np.issubdtype(pred.dtype,np.integer) or np.any(pred<0):
            raise RuntimeError(f"Invalid predicted labels: {stem}")
        pred_ids=np.unique(pred[pred>0]); gt_ids=np.unique(gt[gt>0])
        if len(pred_ids) and not np.array_equal(pred_ids,np.arange(1,int(pred_ids.max())+1)):
            raise RuntimeError(f"Non-compact label IDs in {label_path}")
        pred_features=extract_features(pred)
        gt_features=extract_features(gt)
        if [r["ID"] for r in pred_features]!=pred_ids.tolist():
            raise RuntimeError(f"Feature IDs mismatch: {stem}")
        feature_path=FEATURES/f"{stem}_features.csv"
        write_csv(feature_path,pred_features,FIELDS)
        pf={r["ID"]:r for r in pred_features}; gf={r["ID"]:r for r in gt_features}
        matches=greedy_iou_matches(gt,pred,0.5)
        for g,p,iou in matches:
            row={"case":stem,"gt_id":g,"pred_id":p,"iou":iou}
            for key in NUMERIC:
                row[f"gt_{key}"]=gf[g][key]
                row[f"pred_{key}"]=pf[p][key]
                row[f"abs_error_{key}"]=abs(float(pf[p][key])-float(gf[g][key]))
            matched_rows.append(row)
        per_image.append({
            "case":stem,"gt_instances":len(gt_ids),"pred_instances":len(pred_ids),
            "matched_iou_gt50":len(matches),"gt_unmatched":len(gt_ids)-len(matches),
            "pred_unmatched":len(pred_ids)-len(matches),
            "feature_rows":len(pred_features),"feature_csv":str(feature_path)
        })
        for label,rows in [("GT",gt_features),("Prediction",pred_features)]:
            for key in NUMERIC:
                vals=[float(r[key]) for r in rows]
                feature_rows.append({"case":stem,"source":label,"feature":key,
                                     "mean":mean(vals) if vals else "",
                                     "median":median(vals) if vals else "",
                                     "n":len(vals)})
    write_csv(FEATURES/"per_image_validation.csv",per_image,list(per_image[0]))
    write_csv(FEATURES/"feature_distribution.csv",feature_rows,list(feature_rows[0]))
    if matched_rows:
        write_csv(FEATURES/"matched_feature_errors_iou50.csv",matched_rows,list(matched_rows[0]))
    summary={}
    for key in NUMERIC:
        vals=[float(r[f"abs_error_{key}"]) for r in matched_rows]
        summary[key]={"matched_n":len(vals),"mean_absolute_error":mean(vals) if vals else None,
                      "median_absolute_error":median(vals) if vals else None}
    summary.update({"images":len(files),"gt_instances":sum(r["gt_instances"] for r in per_image),
                    "pred_instances":sum(r["pred_instances"] for r in per_image),
                    "matched_iou_gt50":len(matched_rows),
                    "feature_fields":FIELDS,
                    "note":"XML is used only for validation and feature-error analysis; prediction labels are precomputed from the locked final configuration."})
    (FEATURES/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
