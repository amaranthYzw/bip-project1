"""Development-only GT and official-style metrics (original AJI, not AJI+)."""
import xml.etree.ElementTree as ET
import numpy as np
from skimage import draw

def gtmap(path, shape):
    # Same rasterization convention as historical v0. MATLAB poly2mask
    # may differ at polygon boundaries; first region wins overlaps.
    g = np.zeros(shape, np.int32)
    for i,r in enumerate(ET.parse(path).findall(".//Region"),1):
        v=r.findall("./Vertices/Vertex")
        if len(v)<3:
            continue
        x,y=np.array([(float(a.attrib["X"]),float(a.attrib["Y"])) for a in v]).T
        rr,cc=draw.polygon(y-1,x-1,shape)
        keep=g[rr,cc]==0
        g[rr[keep],cc[keep]]=i
    return g

def compact(labels):
    ids, inv=np.unique(labels,return_inverse=True)
    return (inv.reshape(labels.shape)+(0 if ids[0]==0 else 1)).astype(np.int64)

def metrics(g,p):
    if g.shape!=p.shape or g.ndim!=2:
        raise ValueError("Label maps must have identical 2D shapes")
    if any(not np.issubdtype(x.dtype,np.integer) or np.any(x<0) for x in (g,p)):
        raise ValueError("Expected nonnegative integer label maps")
    g=compact(g); p=compact(p)
    a=np.bincount(g.ravel()); b=np.bincount(p.ravel()); n=len(b)
    ng=len(a)-1; npred=len(b)-1
    z=(g>0)&(p>0); tp=int(z.sum())
    gs=int((g>0).sum()); ps=int((p>0).sum())
    dice=2*tp/(gs+ps) if gs+ps else 1.
    if not ng or not npred:
        aji=1. if not ng and not npred else 0.
    else:
        inter=np.bincount(g[z]*n+p[z],minlength=len(a)*n).reshape(len(a),n)[1:,1:]
        union=a[1:,None]+b[None,1:]-inter
        j=(inter/np.maximum(union,1)).argmax(1); ii=np.arange(ng)
        ok=inter[ii,j]>0
        used=np.zeros(npred,bool); used[j[ok]]=True
        den=a[1:][~ok].sum()+union[ii[ok],j[ok]].sum()+b[1:][~used].sum()
        aji=float(inter[ii[ok],j[ok]].sum()/den)
    return dict(dice=float(dice),aji=aji,count_error=abs(ng-npred),gt_count=ng,pred_count=npred,
                precision=tp/ps if ps else float(gs==0),recall=tp/gs if gs else float(ps==0))

def stain_density(rgb,g):
    I=rgb.astype(float)/255
    tissue=(I @ np.array([.298936,.587043,.114021]))<.96
    if tissue.sum()<100: tissue=np.ones(g.shape,bool)
    h=np.array([.650,.704,.286]); h/=np.linalg.norm(h)
    e=np.array([.072,.990,.105]); e/=np.linalg.norm(e)
    r=np.cross(h,e); r/=np.linalg.norm(r)
    H=np.maximum((-np.log(np.maximum(I,1/255))) @ np.linalg.inv(np.stack([h,e,r])),0)[:,:,0]
    return float(np.median(H[tissue])),float(1e6*len(np.unique(g[g>0]))/tissue.sum())
