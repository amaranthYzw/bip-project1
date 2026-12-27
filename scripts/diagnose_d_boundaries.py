#!/usr/bin/env python3
"""Local boundary-quality audit for accepted Part-D Path cuts, Course37 only."""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

BASE=Path(__file__).resolve().parents[1]
EVIDENCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from src.io import image_files,read_image,load_config
from src.preprocessing import preprocess
from src.foreground import segment_foreground
from src.seed_detection import detect_seeds
from src.evaluation import gtmap
from part_d_bonus.boundary_bonus import propose

from src.paths import IMAGE_DIR as IMG
from src.paths import ANNOTATION_DIR as ANN
FINAL=load_config(EVIDENCE/"configs/FINAL_LOCKED.json")

def internal_boundaries(labels,region):
    h,w=labels.shape
    b=np.zeros((h,w),bool)
    for a,bv,ra,rb,sa,sb in [
        (labels[:,:-1],labels[:,1:],region[:,:-1],region[:,1:],(slice(None),slice(None,-1)),(slice(None),slice(1,None))),
        (labels[:-1,:],labels[1:,:],region[:-1,:],region[1:,:],(slice(None,-1),slice(None)),(slice(1,None),slice(None)))
    ]:
        m=ra&rb&(a>0)&(bv>0)&(a!=bv)
        b[sa]|=m; b[sb]|=m
    return b

def boundary_scores(gtb,pb,tol):
    ng=int(gtb.sum()); npred=int(pb.sum())
    if ng==0 and npred==0: return 1.0,1.0,1.0
    if ng==0 or npred==0: return 0.0,0.0,0.0
    dg=ndi.distance_transform_edt(~gtb)
    dp=ndi.distance_transform_edt(~pb)
    precision=float(np.mean(dg[pb]<=tol))
    recall=float(np.mean(dp[gtb]<=tol))
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    return precision,recall,f1

def main():
    files=image_files(IMG)
    if len(files)!=37: raise RuntimeError(f"Expected 37 images, got {len(files)}")
    rows=[]
    for path in files:
        image=read_image(path)
        gt=gtmap(ANN/f"{path.stem}.xml",image.shape[:2])
        feat=preprocess(image,FINAL["preprocessing"])
        mask=segment_foreground(feat,FINAL["foreground"])
        markers=detect_seeds(feat,mask,FINAL["seed_detection"])
        dt=ndi.distance_transform_edt(mask)
        base=watershed(-dt,markers,mask=mask)
        proposals,cc,flags=propose(feat,mask,markers,base,None,dt,["Path"])
        accepted=np.flatnonzero(flags["Path"])
        for rid in accepted:
            yy,xx=np.nonzero(cc==rid)
            if not len(yy): continue
            y0,y1=max(0,yy.min()-1),min(cc.shape[0],yy.max()+2)
            x0,x1=max(0,xx.min()-1),min(cc.shape[1],xx.max()+2)
            sl=(slice(y0,y1),slice(x0,x1))
            region=(cc[sl]==rid)
            g=gt[sl]; b=base[sl]; p=proposals["Path"][sl]
            gb=internal_boundaries(g,region)
            bb=internal_boundaries(b,region)
            pb=internal_boundaries(p,region)
            bp1=boundary_scores(gb,bb,1)
            pp1=boundary_scores(gb,pb,1)
            bp2=boundary_scores(gb,bb,2)
            pp2=boundary_scores(gb,pb,2)
            gt_ids=np.unique(g[region & (g>0)])
            rows.append({
                "case":path.stem,"component_id":int(rid),"area":int(region.sum()),
                "gt_nuclei_in_component":len(gt_ids),
                "gt_boundary_pixels":int(gb.sum()),
                "watershed_boundary_pixels":int(bb.sum()),
                "path_boundary_pixels":int(pb.sum()),
                "watershed_boundary_f1_tol1":bp1[2],
                "path_boundary_f1_tol1":pp1[2],
                "delta_boundary_f1_tol1":pp1[2]-bp1[2],
                "watershed_boundary_f1_tol2":bp2[2],
                "path_boundary_f1_tol2":pp2[2],
                "delta_boundary_f1_tol2":pp2[2]-bp2[2],
            })
    out=EVIDENCE/"outputs"/"diagnostics"; out.mkdir(parents=True,exist_ok=True)
    if rows:
        with (out/"D_path_local_boundary.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    by={}
    for r in rows:
        k=str(r["gt_nuclei_in_component"])
        by.setdefault(k,[]).append(r)
    summary={"accepted_path_components":len(rows),"groups":{}}
    for k,items in by.items():
        summary["groups"][k]={
            "n":len(items),
            "mean_watershed_boundary_f1_tol2":float(np.mean([x["watershed_boundary_f1_tol2"] for x in items])),
            "mean_path_boundary_f1_tol2":float(np.mean([x["path_boundary_f1_tol2"] for x in items])),
            "mean_delta_boundary_f1_tol2":float(np.mean([x["delta_boundary_f1_tol2"] for x in items])),
            "path_improved_components_tol2":int(sum(x["delta_boundary_f1_tol2"]>0 for x in items)),
            "path_declined_components_tol2":int(sum(x["delta_boundary_f1_tol2"]<0 for x in items))
        }
    summary["overall"]={
        "mean_watershed_boundary_f1_tol2":float(np.mean([x["watershed_boundary_f1_tol2"] for x in rows])),
        "mean_path_boundary_f1_tol2":float(np.mean([x["path_boundary_f1_tol2"] for x in rows])),
        "mean_delta_boundary_f1_tol2":float(np.mean([x["delta_boundary_f1_tol2"] for x in rows])),
        "path_improved_components_tol2":int(sum(x["delta_boundary_f1_tol2"]>0 for x in rows)),
        "path_declined_components_tol2":int(sum(x["delta_boundary_f1_tol2"]<0 for x in rows))
    }
    (out/"D_path_local_boundary_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
