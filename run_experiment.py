"""Development evaluator. Ground truth is never passed to predict()."""
import argparse,json,time
from pathlib import Path
from statistics import mean
import cv2,numpy as np
from src.io import load_config,image_files,read_image,write_csv
from src.pipeline import predict
from src.evaluation import gtmap,metrics,stain_density
from src.visualize import preview

ROOT=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default=str(ROOT/"configs/baseline_v0.yaml"))
    ap.add_argument("--data-dir",default=str(ROOT/"data"))
    ap.add_argument("--split",choices=["all","dev","val"],default="all")
    ap.add_argument("--output-dir",default=str(ROOT/"outputs/baseline_v0"))
    ap.add_argument("--preview",action="store_true")
    a=ap.parse_args();cv2.setNumThreads(4)
    config=load_config(a.config)
    data=Path(a.data_dir);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    files=image_files(data/"Tissue Images")
    splits=json.loads((ROOT/"configs/splits.json").read_text())
    if a.split!="all":
        files=[p for p in files if p.stem in splits[a.split]]
        if set(p.stem for p in files)!=set(splits[a.split]):raise ValueError("Missing split images")
    rows=[]
    for path in files:
        im=read_image(path);start=time.perf_counter()
        labels,stages=predict(im,config,True);sec=time.perf_counter()-start
        gt=gtmap(data/"Annotations"/f"{path.stem}.xml",im.shape[:2])
        row=dict(case=path.stem,**metrics(gt,labels),seconds=sec)
        row["stain_score"],row["density"]=stain_density(im,gt)
        row["unassigned_foreground"]=int(np.sum(stages["mask"]&(stages["initial"]==0)))
        rows.append(row)
        if a.preview:preview(out/f"{path.stem}.png",im,gt,labels)
        print(path.stem,round(row["dice"],4),round(row["aji"],4),row["count_error"],flush=True)
    keys=["dice","aji","count_error","precision","recall","seconds"]
    summary=dict(split=a.split,images=len(rows),**{k:mean(r[k] for r in rows) for k in keys})
    write_csv(out/"per_image.csv",rows);write_csv(out/"summary.csv",[summary])
    stability=[]
    for key in ["stain_score","density"]:
        ordered=sorted(rows,key=lambda r:r[key])
        for i,group in enumerate(["low","medium","high"]):
            rr=[r for j,r in enumerate(ordered,1) if min(3,int(np.ceil(3*j/len(ordered))))==i+1]
            if rr:stability.append(dict(condition=key,group=group,images=len(rr),**{k:mean(r[k] for r in rr) for k in keys[:3]}))
    write_csv(out/"stability.csv",stability)
    (out/"config.json").write_text(json.dumps(config,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
