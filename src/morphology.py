"""Part E: required per-instance measurements."""
import numpy as np
from skimage.measure import regionprops

FIELDS = ["ID","CentroidX","CentroidY","Area","Perimeter","Circularity",
          "Eccentricity","Solidity","AspectRatio"]

def extract_features(labels):
    table = []
    for r in regionprops(labels):
        perimeter = float(r.perimeter)
        minor = float(r.axis_minor_length)
        table.append(dict(ID=int(r.label), CentroidX=float(r.centroid[1]+1),
            CentroidY=float(r.centroid[0]+1), Area=int(r.area), Perimeter=perimeter,
            Circularity=float(4*np.pi*r.area/perimeter**2) if perimeter else 0.0,
            Eccentricity=float(r.eccentricity), Solidity=float(r.solidity),
            AspectRatio=float(r.axis_major_length/minor) if minor else 0.0))
    return table
