"""Part B: nuclear foreground segmentation."""
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology

def segment_foreground(features, config):
    x = filters.gaussian(features, sigma=config["sigma"], preserve_range=True)
    if x.max() == x.min():
        return np.zeros(x.shape, dtype=bool)
    mask = x > filters.threshold_otsu(x)
    mask = morphology.opening(mask, morphology.disk(config["opening_radius"]))
    mask = ndi.binary_fill_holes(mask)
    lab = ndi.label(mask)[0]
    cnt = np.bincount(lab.ravel())
    return (lab > 0) & (cnt[lab] >= config["min_component_area"])
