"""Shared I/O. Inference never loads annotations."""
import csv,json
from pathlib import Path
import cv2
import numpy as np
import tifffile

def load_config(path):
    # Configuration files are JSON syntax, a valid subset of YAML 1.2.
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def image_files(path):
    files=sorted(p for p in Path(path).iterdir() if p.is_file() and p.suffix.lower() in {".tif",".tiff"})
    if not files:
        raise ValueError(f"No TIFF images: {path}")
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate image stems")
    return files

def read_image(path):
    # imdecode handles paths with spaces or non-ASCII characters on Windows.
    bgr=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)

def write_csv(path, rows, fields=None):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def save_labels(path, labels):
    dtype=np.uint16 if labels.max()<=65535 else np.uint32
    tifffile.imwrite(path,labels.astype(dtype),photometric="minisblack")
