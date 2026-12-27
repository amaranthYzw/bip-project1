"""Part D: standard watershed and the team's instance-separation candidates."""
import numpy as np
from scipy import ndimage as ndi
from skimage import segmentation

def separate_instances(features, mask, markers, config):
    method = config.get("method", "watershed")
    if method in {"K5", "Space", "K5_Space", "Path", "K5_Path", "SpacePath", "K5_SpacePath"}:
        from part_d_bonus.combined import separate_instances as separate_d
        return separate_d(features, mask, markers, {"method": method})
    dt = ndi.distance_transform_edt(mask)
    return segmentation.watershed(
        -dt, markers, mask=mask, compactness=float(config.get("compactness", 0))
    )
