"""Part B: smoothed CBM windows, local DoG support and solidity on rescued nuclei."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage import filters, measure, morphology


def _cbm_mean(x, cfg):
    """Choose half, nominal or double window per tile, then blend the means."""
    block, bins = cfg["block_size"], cfg["bins"]
    # Align partial blocks to their parent. Pad the histogram grid only.
    parent = 2 * block
    padded = np.pad(x, [(0, -n % parent) for n in x.shape], mode="symmetric")
    height, width = padded.shape
    ny, nx = height // block, width // block
    lo = padded.min()
    values = ((padded - lo) * (bins / (padded.max() - lo))).astype(np.int32)
    tiles = np.minimum(values, bins - 1).reshape(ny, block, nx, block).transpose(0, 2, 1, 3)
    # Offset each histogram by its tile index so one bincount handles all tiles.
    keys = tiles.reshape(ny * nx, -1) + bins * np.arange(ny * nx)[:, None]
    counts = np.bincount(keys.ravel(), minlength=ny * nx * bins).reshape(-1, bins)
    smooth = ndi.gaussian_filter1d(counts.astype(float), cfg["hist_sigma"], axis=1)
    windows = np.full(ny * nx, parent, dtype=np.int32)
    for i, hist in enumerate(smooth):
        top = hist.max()
        peaks = find_peaks(np.r_[0., hist, 0.], distance=cfg["peak_distance"],
                           height=cfg["peak_height"] * top,
                           prominence=cfg["peak_prominence"] * top)[0] - 1
        if len(peaks) > 2:
            windows[i] = block // 2
        elif len(peaks) == 2:
            mid = (peaks[0] + peaks[1] + 1) // 2
            left = counts[i, :mid].sum() / (block * block)
            if min(left, 1 - left) >= cfg["min_class_fraction"]:
                windows[i] = block

    grid = windows.reshape(ny, nx)
    local = np.zeros_like(x)
    for w in (block // 2, block, parent):
        weight = cv2.resize((grid == w).astype(float), (width, height),
                            interpolation=cv2.INTER_LINEAR)
        local += weight[:x.shape[0], :x.shape[1]] * cv2.blur(
            x, (w, w), borderType=cv2.BORDER_REFLECT)
    return local


def _recover_small(x, labels, keep, cfg):
    """Reconsider only whole components rejected by the area cutoff."""
    y, col = np.nonzero(labels)
    ids = labels[y, col]
    areas = np.bincount(ids, minlength=keep.size)
    candidates = (areas >= cfg["min_area"]) & ~keep
    if not candidates.any():
        return

    # Assign each component to one reference tile by its centroid.
    size = cfg["tile_size"]

    def tile_index(coords):
        sums = np.bincount(ids, weights=coords, minlength=keep.size)
        return (sums / np.maximum(areas, 1)).astype(np.int64) // size

    tile = tile_index(y) * ((x.shape[1] + size - 1) // size) + tile_index(col)
    fine, mid, coarse = (cv2.GaussianBlur(x, (0, 0), s) for s in cfg["dog_sigmas"])
    response = np.maximum(fine - mid, mid - coarse)
    peaks = np.full(keep.size, -np.inf)
    np.maximum.at(peaks, ids, response[y, col])
    supported = np.zeros_like(keep)
    for t in np.unique(tile[candidates]):
        ref = peaks[keep & (tile == t)]
        if len(ref) >= cfg["min_references"]:
            threshold = np.percentile(ref, cfg["dog_percentile"])
            supported |= candidates & (tile == t) & (peaks >= threshold)

    # Keep the original IDs. Large components neither need nor receive this test.
    if supported.any():
        for region in measure.regionprops(np.where(supported[labels], labels, 0)):
            if region.solidity >= cfg["min_solidity"]:
                keep[region.label] = True


def segment_foreground(features, config):
    """Higher feature values indicate stronger nuclear staining. v0 keys still work."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite H x W feature map")
    x = filters.gaussian(x, sigma=config["sigma"], preserve_range=True)
    # A few very dark pixels can raise the global threshold on a pale slide.
    if "clip_percentile" in config:
        high = np.percentile(x, config["clip_percentile"])
        if high > x.min():  # keep sparse signals when most of the map is flat
            x = np.minimum(x, high)
    if np.ptp(x) == 0:
        return np.zeros(x.shape, bool)

    threshold = filters.threshold_otsu(x)
    weight = config.get("local_weight", 0.0)
    if weight:
        if "cbm" in config:
            local = _cbm_mean(x, config["cbm"])
        else:  # Earlier fixed-window experiments
            w = config["window"]
            local = cv2.blur(x, (w, w), borderType=cv2.BORDER_REFLECT)
        local += config["std_offset"] * x.std()
        threshold = (1 - weight) * threshold + weight * local
    mask = x > threshold
    mask = morphology.opening(mask, morphology.disk(config["opening_radius"]))
    mask = ndi.binary_fill_holes(mask)
    if not mask.any():
        return mask

    # Thickness is a scale proxy, not a count or an estimate of individual IDs.
    minimum = config["min_component_area"]
    if "area_factor" in config:
        if mask.all():
            minimum = config["area_cap"]
        else:
            dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            radius = np.percentile(dist[mask], config["distance_percentile"])
            minimum = np.clip(config["area_factor"] * radius**2, minimum, config["area_cap"])
    labels, _ = ndi.label(mask)
    keep = np.bincount(labels.ravel()) >= minimum
    keep[0] = False
    if "rescue" in config:
        _recover_small(x, labels, keep, config["rescue"])
    return keep[labels]
