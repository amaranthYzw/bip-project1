#!/usr/bin/env python3
"""Diagnostics for the selected D Path correction and E density-aware refinement."""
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
from src.instance_separation import separate_instances
from src.postprocessing import refine_instances,_label_density,_label_area_q90
from part_d_bonus.boundary_bonus import propose

from src.paths import IMAGE_DIR as IMG
FINAL=load_config(EVIDENCE/"configs/FINAL_LOCKED.json")

def main():
    files=image_files(IMG)
    if len(files)!=37: raise RuntimeError(f"Expected 37 images, got {len(files)}")
    d_rows=[]; e_rows=[]
    for path in files:
        image=read_image(path)
        features=preprocess(image,FINAL["preprocessing"])
        mask=segment_foreground(features,FINAL["foreground"])
        markers=detect_seeds(features,mask,FINAL["seed_detection"])
        dt=ndi.distance_transform_edt(mask)
        base=watershed(-dt,markers,mask=mask)
        proposals,cc,flags=propose(features,mask,markers,base,None,dt,["Path"])
        _,counts=np.unique(cc[markers>0],return_counts=True)
        n_two=int(np.count_nonzero(counts==2))
        n_multi=int(np.count_nonzero(counts>2))
        accepted=int(np.count_nonzero(flags["Path"]))
        notches=int(np.count_nonzero(flags["notches"]))
        path_labels=separate_instances(features,mask,markers,FINAL["instance_separation"])
        changed=int(np.count_nonzero(path_labels!=base))
        d_rows.append({
            "case":path.stem,"foreground_components":int(cc.max()),
            "two_seed_components":n_two,"multi_seed_components":n_multi,
            "two_seed_components_with_notches":notches,
            "accepted_path_cuts":accepted,
            "path_changed_pixels":changed,
            "corrected_fraction_of_two_seed_components":accepted/n_two if n_two else 0.0
        })

        initial=path_labels
        pp=FINAL["postprocessing"]
        density=_label_density(initial,image)
        q90=_label_area_q90(initial)
        areas=np.bincount(initial.ravel())[1:]
        areas=areas[areas>0]
        med=float(np.median(areas)) if len(areas) else 0.0
        dense=(density is not None and density>float(pp.get("density_limit",0))
               and q90<=float(pp.get("dense_q90_limit",700)))
        if dense:
            small_threshold=min(float(pp.get("dense_merge_cap",70)),
                                float(pp.get("dense_merge_ratio",0.25))*med)
            branch="dense_reseed_and_merge"
            small_labels=int(np.count_nonzero(areas<small_threshold))
        else:
            small_threshold=int(round(np.clip(float(pp.get("remove_area_ratio",0.5))*med,
                                              float(pp.get("remove_area_min",40)),
                                              float(pp.get("remove_area_max",160)))))
            branch="adaptive_small_instance_filter"
            small_labels=int(np.count_nonzero(areas<small_threshold))
        final=refine_instances(image,initial.copy(),pp)
        n0=int(np.unique(initial[initial>0]).size)
        n1=int(np.unique(final[final>0]).size)
        e_rows.append({
            "case":path.stem,"label_density_per_million_tissue_pixels":density if density is not None else "",
            "label_area_q90":q90,"median_label_area":med,"branch":branch,
            "small_label_threshold":small_threshold,"labels_below_threshold_before":small_labels,
            "instances_before":n0,"instances_after":n1,
            "instance_count_change":n1-n0,
            "foreground_pixels_before":int((initial>0).sum()),
            "foreground_pixels_after":int((final>0).sum()),
            "foreground_pixels_removed":int((initial>0).sum()-(final>0).sum())
        })
    out=EVIDENCE/"outputs"/"diagnostics"; out.mkdir(parents=True,exist_ok=True)
    for name,rows in [("D_path_diagnostics.csv",d_rows),("E_density_diagnostics.csv",e_rows)]:
        with (out/name).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    branches={}
    for r in e_rows: branches[r["branch"]]=branches.get(r["branch"],0)+1
    summary={
        "images":len(files),
        "D_total_two_seed_components":sum(r["two_seed_components"] for r in d_rows),
        "D_total_accepted_path_cuts":sum(r["accepted_path_cuts"] for r in d_rows),
        "D_total_path_changed_pixels":sum(r["path_changed_pixels"] for r in d_rows),
        "E_branch_counts":branches,
        "E_total_instances_before":sum(r["instances_before"] for r in e_rows),
        "E_total_instances_after":sum(r["instances_after"] for r in e_rows),
        "E_total_foreground_pixels_removed":sum(r["foreground_pixels_removed"] for r in e_rows)
    }
    (out/"D_E_diagnostics_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__": main()
