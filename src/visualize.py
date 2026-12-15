"""Optional side-by-side development preview; colors encode instance IDs."""
import numpy as np
import cv2

def color_labels(labels):
    rng=np.random.default_rng(42)
    palette=rng.integers(45,256,size=(int(labels.max())+1,3),dtype=np.uint8)
    palette[0]=0
    return palette[labels]

def preview(path,image,gt,labels):
    panels=np.concatenate([image,color_labels(gt),color_labels(labels)],axis=1)
    ok,buf=cv2.imencode(".png",cv2.cvtColor(panels,cv2.COLOR_RGB2BGR))
    if not ok: raise OSError("PNG encoding failed")
    buf.tofile(path)
