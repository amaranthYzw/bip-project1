"""Part E: density-aware instance postprocessing.

The initial marker-controlled watershed tends to over-segment pale and
medium-density slides (small fragments inside one nucleus) while it
under-segments very dense slides (several nuclei merged into one label).

Final method:

- estimate the initial label density from the RGB tissue area;
- in dense images without unusually large labels, re-seed the foreground with
  a circular neighborhood, use Euclidean peak spacing, and run the
  distance-transform watershed. Then merge tiny adjacent fragments with
  an area threshold relative to the input median. Rank adjacent partners
  by the change in solidity without deleting pixels;
- in the other images, merge small labels into their largest neighbour and
  remove residual fragments;
- compact the label IDs so that they match the feature table.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, segmentation
from skimage.morphology import disk, convex_hull_image


def _adjacency(labels):
    pairs = []
    a, b = labels[:, :-1], labels[:, 1:]
    m = (a > 0) & (b > 0) & (a != b)
    if m.any():
        pairs.append(np.sort(np.stack([a[m], b[m]], axis=1), axis=1))
    a, b = labels[:-1], labels[1:]
    m = (a > 0) & (b > 0) & (a != b)
    if m.any():
        pairs.append(np.sort(np.stack([a[m], b[m]], axis=1), axis=1))
    if not pairs:
        return {}
    p, _ = np.unique(np.concatenate(pairs), axis=0, return_counts=True)
    adj = {}
    for i, j in p:
        adj.setdefault(int(i), set()).add(int(j))
        adj.setdefault(int(j), set()).add(int(i))
    return adj


def _merge_small(labels, merge_area):
    n = int(labels.max())
    if n == 0:
        return labels
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    small = counts < merge_area
    small[0] = False
    if not small.any():
        return labels

    adj = _adjacency(labels)
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k in np.flatnonzero(small):
        neighbours = adj.get(int(k))
        if not neighbours:
            continue
        j = max(neighbours, key=lambda z: counts[z])
        rk, rj = find(int(k)), find(j)
        if rk != rj:
            parent[rk] = rj

    roots = np.array([find(i) for i in range(n + 1)], dtype=labels.dtype)
    return roots[labels]


def _merge_by_solidity(labels, threshold, policy="gain"):
    """Rank neighbors of small labels. Pair scores use the pre-merge labels.

    gain: maximize S(i union j) - (S(i)+S(j))/2.
    final: maximize only the solidity of the merged object.
    positive: require a strictly positive gain.
    strict: require positive gain and combined area below 700 pixels.
    Scores are computed before applying the union-find mapping.
    """
    if policy not in {"gain", "final", "positive", "strict", "area"}:
        raise ValueError("Unknown dense merge policy")
    if policy == "area":
        return _merge_small(labels, threshold)
    counts = np.bincount(labels.ravel())
    boxes = ndi.find_objects(labels)
    adj = _adjacency(labels)
    parent = np.arange(len(counts))
    cached = {}

    def find(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def solidity(mask):
        n = int(mask.sum())
        return n / max(n, int(convex_hull_image(mask).sum()))

    def single(k):
        if k not in cached:
            cached[k] = solidity(labels[boxes[k - 1]] == k)
        return cached[k]

    for i in np.flatnonzero((counts > 0) & (counts < threshold)):
        adjacent = adj.get(int(i))
        if not adjacent or not i:
            continue
        if len(adjacent) == 1 and policy in {"gain", "final"}:
            target = next(iter(adjacent))
        else:
            scores = []
            for j in sorted(adjacent):
                if policy == "strict" and counts[i] + counts[j] >= 700:
                    continue
                box = tuple(slice(min(u.start, v.start), max(u.stop, v.stop))
                            for u, v in zip(boxes[i - 1], boxes[j - 1]))
                local = labels[box]
                merged = solidity((local == i) | (local == j))
                score = merged
                if policy != "final":
                    score -= (single(i) + single(j)) / 2
                if policy in {"positive", "strict"} and score <= 0:
                    continue
                scores.append((score, counts[j], -j))
            if not scores:
                continue
            target = -max(scores)[2]
        parent[find(i)] = find(target)

    roots = np.array([find(i) for i in range(len(counts))], dtype=labels.dtype)
    return roots[labels]


def _remove_small(labels, remove_area):
    n = int(labels.max())
    if n == 0:
        return labels
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    keep = counts >= remove_area
    keep[0] = False
    return np.where(keep[labels], labels, 0).astype(labels.dtype)


def _compact(labels):
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return np.zeros(labels.shape, dtype=np.int32)
    mapping = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    mapping[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return mapping[labels]


def _split_large(labels, area, min_distance):
    """Split every large label that contains several distance peaks."""
    out = labels.astype(np.int32, copy=True)
    if out.max() == 0:
        return out
    next_id = int(out.max()) + 1
    for r in measure.regionprops(out):
        if r.area < area:
            continue
        sl = (slice(r.bbox[0], r.bbox[2]), slice(r.bbox[1], r.bbox[3]))
        local = out[sl] == r.label
        dt = ndi.distance_transform_edt(local)
        coords = feature.peak_local_max(dt, min_distance=min_distance,
                                        labels=local, exclude_border=False)
        if len(coords) <= 1:
            continue
        markers = np.zeros(local.shape, np.int32)
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        ws = segmentation.watershed(-dt, markers, mask=local, compactness=0)
        for j in range(1, len(coords) + 1):
            out[sl][ws == j] = next_id
            next_id += 1
    return out


def _resegment_dense(labels, min_distance):
    """Re-seed the initial foreground with a shorter peak distance."""
    mask = labels > 0
    if not mask.any():
        return labels.astype(np.int32, copy=False)
    dt = ndi.distance_transform_edt(mask)
    # Match the circular peak neighborhood to Euclidean distance.
    coords = feature.peak_local_max(
        dt, min_distance=min_distance, labels=mask, exclude_border=True,
        footprint=disk(min_distance), p_norm=2,
    )
    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)

    # A border component can have no peak. Keep one marker per such
    # 4-connected component to preserve the entire original foreground.
    components, n = ndi.label(mask)
    present = np.unique(components[markers > 0])
    missing = np.setdiff1d(np.arange(1, n + 1), present)
    if missing.size:
        extra = np.asarray(ndi.maximum_position(dt, labels=components, index=missing))
        markers[tuple(extra.T)] = len(coords) + np.arange(1, missing.size + 1)
    return segmentation.watershed(-dt, markers, mask=mask, compactness=0)


def _label_density(labels, image):
    rgb = np.asarray(image, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tissue = (rgb[:, :, :3] / 255.0 @
                  np.array([0.298936, 0.587043, 0.114021])) < 0.96
    if tissue.sum() < 100:
        return None
    ids = np.unique(labels)
    n = int((ids > 0).sum())
    return 1e6 * n / float(tissue.sum())


def _label_area_q90(labels):
    counts = np.bincount(labels.ravel())
    if len(counts) <= 1:
        return 0.0
    areas = counts[1:]
    return float(np.percentile(areas[areas > 0], 90))


def refine_instances(image, labels, config):
    """Density-aware postprocessing of the initial instance labels."""
    labels = np.asarray(labels)
    if labels.size == 0 or not labels.any():
        return labels.astype(np.int32, copy=False)
    # Empty config preserves the exact public initial detector identity operation.
    if not config:
        return labels

    labels = labels.astype(np.int32, copy=True)
    density_limit = float(config.get("density_limit", 0.0))
    if density_limit > 0 and image is not None:
        density = _label_density(labels, image)
        if density is not None and density > density_limit:
            q90 = _label_area_q90(labels)
            if q90 <= float(config.get("dense_q90_limit", 700.0)):
                areas = np.bincount(labels.ravel())[1:]
                median = float(np.median(areas[areas > 0]))
                merge_threshold = min(
                    float(config.get("dense_merge_cap", 70)),
                    float(config.get("dense_merge_ratio", 0.25)) * median,
                )
                dense = _resegment_dense(
                    labels, int(config.get("dense_min_distance", 6)))
                if merge_threshold > 1:
                    dense = _merge_by_solidity(
                        dense, merge_threshold, config.get("dense_merge_policy", "gain")
                    )
                return _compact(dense)

    split_area = int(config.get("split_area", 0))
    if split_area > 1:
        labels = _split_large(labels, split_area,
                              int(config.get("split_min_distance", 4)))

    merge_area = int(config.get("merge_area", 100))
    remove_area = int(config.get("remove_area", 60))
    if merge_area > 1:
        labels = _merge_small(labels, merge_area)
    if "remove_area_ratio" in config:
        areas = np.bincount(labels.ravel())[1:]
        areas = areas[areas > 0]
        median_area = float(np.median(areas)) if areas.size else 0.0
        remove_area = int(round(np.clip(
            float(config["remove_area_ratio"]) * median_area,
            float(config.get("remove_area_min", 40)),
            float(config.get("remove_area_max", 160)),
        )))
    if remove_area > 1:
        labels = _remove_small(labels, remove_area)
    return _compact(labels)

