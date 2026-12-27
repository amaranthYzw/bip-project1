#!/usr/bin/env python3
"""Run one fixed-config pipeline on exactly the 37 course images."""
import argparse, csv, json, sys, time
from pathlib import Path
from statistics import mean
import numpy as np

BASE = Path(__file__).resolve().parents[1]
EVIDENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from src.io import image_files, read_image, load_config
from src.pipeline import predict
from src.evaluation import gtmap, metrics

from src.paths import IMAGE_DIR as IMG
from src.paths import ANNOTATION_DIR as ANN

def merge_split_counts(gt, pred):
    valid=(gt>0)&(pred>0)
    if not valid.any():
        return 0,0
    pairs=np.unique(np.stack([gt[valid],pred[valid]],axis=1),axis=0)
    gt_degree=np.bincount(pairs[:,0])
    pred_degree=np.bincount(pairs[:,1])
    split=int(np.count_nonzero(gt_degree[1:]>1))
    merge=int(np.count_nonzero(pred_degree[1:]>1))
    return split,merge

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    cfg=load_config(args.config)
    files=image_files(IMG)
    if len(files)!=37:
        raise RuntimeError(f"Expected exactly 37 course images, got {len(files)}")
    rows=[]
    for path in files:
        xml=ANN/f"{path.stem}.xml"
        if not xml.exists(): raise FileNotFoundError(xml)
        image=read_image(path)
        t0=time.perf_counter()
        labels,stages=predict(image,cfg,return_stages=True)
        seconds=time.perf_counter()-t0
        gt=gtmap(xml,image.shape[:2])
        m=metrics(gt,labels)
        split,merge=merge_split_counts(gt,labels)
        rows.append({
            "case":path.stem,**m,"seconds":seconds,
            "seed_count":int(np.count_nonzero(stages["markers"])),
            "mask_pixels":int(stages["mask"].sum()),
            "initial_instances":int(np.unique(stages["initial"][stages["initial"]>0]).size),
            "final_instances":int(np.unique(labels[labels>0]).size),
            "gt_split_instances":split,"pred_merged_instances":merge
        })
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    with (out/"per_image.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary={"images":len(rows)}
    for key in ("dice","aji","count_error","precision","recall","seconds","seed_count","mask_pixels","initial_instances","final_instances","gt_split_instances","pred_merged_instances"):
        summary[f"mean_{key}"]=mean(float(r[key]) for r in rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    (out/"config.json").write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
