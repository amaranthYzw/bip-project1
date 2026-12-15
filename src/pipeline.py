"""Shared pipeline: keep the five module contracts stable."""
import numpy as np
from .preprocessing import preprocess
from .foreground import segment_foreground
from .seed_detection import detect_seeds
from .instance_separation import separate_instances
from .postprocessing import refine_instances

def predict(image, config, return_stages=False):
    features = preprocess(image, config["preprocessing"])
    if features.shape != image.shape[:2] or not np.isfinite(features).all():
        raise ValueError("Invalid feature map")
    mask = segment_foreground(features, config["foreground"])
    if mask.shape != features.shape or mask.dtype != bool:
        raise ValueError("Invalid foreground mask")
    markers = detect_seeds(features, mask, config["seed_detection"])
    if markers.shape != mask.shape or not np.issubdtype(markers.dtype,np.integer) or np.any(markers<0) or np.any((markers>0)&~mask):
        raise ValueError("Invalid markers")
    initial = separate_instances(features, mask, markers, config["instance_separation"])
    labels = refine_instances(image, initial.copy(), config["postprocessing"])
    if labels.shape != mask.shape or not np.issubdtype(labels.dtype,np.integer) or np.any(labels<0):
        raise ValueError("Invalid instance labels")
    labels = labels.astype(np.int32, copy=False)
    if return_stages:
        return labels, dict(features=features, mask=mask, markers=markers, initial=initial)
    return labels
