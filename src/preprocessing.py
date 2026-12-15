"""Part A: RGB -> H&E nuclear feature map."""
from skimage import color
import numpy as np

def preprocess(image, config):
    h = color.rgb2hed(image)[:, :, 0]
    if not np.isfinite(h).all():
        raise ValueError("Non-finite HED features")
    return h
