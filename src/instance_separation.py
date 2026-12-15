"""Part D: marker-controlled watershed."""
from scipy import ndimage as ndi
from skimage import segmentation

def separate_instances(features, mask, markers, config):
    dt = ndi.distance_transform_edt(mask)
    return segmentation.watershed(-dt, markers, mask=mask, compactness=config["compactness"])
