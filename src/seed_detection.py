"""Part C: distance-transform maxima -> labeled markers."""
import numpy as np
from scipy import ndimage as ndi
from skimage import feature

def detect_seeds(features, mask, config):
    dt = ndi.distance_transform_edt(mask)
    coords = feature.peak_local_max(dt, min_distance=config["min_distance"], labels=mask,
                                    exclude_border=config["exclude_border"])
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords)+1)
    return markers
