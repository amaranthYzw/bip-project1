"""Part C: nuclei seed detection methods.

The default path uses the standard peak detector.
All alternative methods are selected only through the Part-C config.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import feature, morphology


def _coords_to_markers(coords, shape):
    markers = np.zeros(shape, dtype=np.int32)
    if len(coords):
        coords = np.asarray(coords, dtype=int)
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1, dtype=np.int32)
    return markers


def _plateau_peaks(distance, mask):
    """Return one representative pixel for each connected regional maximum."""
    maxima = morphology.local_maxima(
        distance, connectivity=2, allow_borders=True
    ) & mask
    components, n_components = ndi.label(maxima)
    if n_components == 0:
        return np.empty((0, 2), dtype=int)
    # Vectorized per-component maxima; avoid a full-image scan per peak.
    positions = ndi.maximum_position(
        distance, labels=components,
        index=np.arange(1, n_components + 1)
    )
    return np.asarray(positions, dtype=int).reshape(-1, 2)


def _greedy_fixed_nms(coords, score, min_distance):
    if len(coords) == 0:
        return coords
    order = np.argsort(score)[::-1]
    accepted = []
    cell_size = max(1, int(min_distance))
    grid = {}
    d2_min = float(min_distance) ** 2
    for idx in order:
        point = coords[idx]
        cell = (int(point[0] // cell_size), int(point[1] // cell_size))
        blocked = False
        for gy in range(cell[0] - 1, cell[0] + 2):
            for gx in range(cell[1] - 1, cell[1] + 2):
                for accepted_idx in grid.get((gy, gx), ()):
                    delta = accepted[accepted_idx] - point
                    if float(np.dot(delta, delta)) < d2_min:
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                break
        if not blocked:
            accepted_idx = len(accepted)
            accepted.append(point)
            grid.setdefault(cell, []).append(accepted_idx)
    return np.asarray(accepted, dtype=int).reshape(-1, 2)


def _adaptive_radius(distance, mask, components):
    """Estimate a typical radius from isolated foreground components.

    Components with exactly one regional maximum are used first. If too few
    such components exist, fall back to the central range of local-maximum
    radii. This estimate uses only the input mask, never XML annotations.
    """
    coords = _plateau_peaks(distance, mask)
    if len(coords) == 0:
        return 4.0
    radii = distance[tuple(coords.T)]
    component_ids = components[tuple(coords.T)]
    counts = np.bincount(component_ids, minlength=int(components.max()) + 1)
    areas = np.bincount(components.ravel())
    isolated = [
        radii[i] for i, cid in enumerate(component_ids)
        if cid > 0 and counts[cid] == 1 and 25 <= areas[cid] <= 1800
    ]
    if len(isolated) >= 5:
        return float(np.median(isolated))
    plausible = radii[(radii >= 2.5) & (radii <= 24.0)]
    if len(plausible):
        return float(np.median(plausible))
    return float(np.median(radii))


def detect_seeds(features, mask, config):
    """Return an integer marker map; all markers are constrained to mask."""
    mask = np.asarray(mask, dtype=bool)
    method = config.get("method", "fixed_peak")

    # Preserve the original v0 implementation and defaults exactly.
    if method == "fixed_peak":
        dt = ndi.distance_transform_edt(mask)
        coords = feature.peak_local_max(
            dt,
            min_distance=int(config.get("min_distance", 8)),
            labels=mask,
            exclude_border=bool(config.get("exclude_border", True)),
        )
        return _coords_to_markers(coords, mask.shape)

    dt = ndi.distance_transform_edt(mask)
    exclude_border = bool(config.get("exclude_border", True))

    if method == "adaptive_scale_policy":
        # Estimate a typical nuclear radius from the input foreground mask only.
        peak_coords = _plateau_peaks(dt, mask)
        peak_radii = dt[tuple(peak_coords.T)] if len(peak_coords) else np.zeros(0)
        median_radius = float(np.median(peak_radii)) if len(peak_radii) else 0.0
        threshold = float(config.get("median_radius_threshold", 4.182873))
        if median_radius >= threshold:
            sigma = float(config.get("large_radius_smooth_sigma", 1.25))
            min_distance = int(config.get("large_radius_min_distance", 5))
        else:
            sigma = float(config.get("small_radius_smooth_sigma", 2.0))
            min_distance = int(config.get("small_radius_min_distance", 7))
        smooth_dt = ndi.gaussian_filter(dt, sigma=sigma)
        coords = feature.peak_local_max(
            smooth_dt, min_distance=min_distance, labels=mask,
            exclude_border=exclude_border,
        )
        return _coords_to_markers(coords, mask.shape)

    if method == "adaptive_policy":
        # Image-only policy selected by leave-one-image-out analysis.
        _, component_count = ndi.label(mask)
        threshold = float(config.get("component_threshold", 638.5))
        if component_count >= threshold:
            sigma = float(config.get("high_component_smooth_sigma", 1.25))
            min_distance = int(config.get("high_component_min_distance", 5))
        else:
            sigma = float(config.get("low_component_smooth_sigma", 0.75))
            min_distance = int(config.get("low_component_min_distance", 7))
        smooth_dt = ndi.gaussian_filter(dt, sigma=sigma)
        coords = feature.peak_local_max(
            smooth_dt,
            min_distance=min_distance,
            labels=mask,
            exclude_border=exclude_border,
        )
        return _coords_to_markers(coords, mask.shape)

    if method == "smoothed_peak":
        sigma = float(config.get("smooth_sigma", 1.0))
        smooth_dt = ndi.gaussian_filter(dt, sigma=sigma)
        coords = feature.peak_local_max(
            smooth_dt,
            min_distance=int(config.get("min_distance", 8)),
            labels=mask,
            exclude_border=exclude_border,
        )
        return _coords_to_markers(coords, mask.shape)

    if method == "h_maxima":
        h = float(config.get("h", 1.0))
        maxima = morphology.h_maxima(dt, h=h) & mask
        components, n_components = ndi.label(maxima)
        if n_components:
            coords = ndi.maximum_position(
                dt, labels=components,
                index=np.arange(1, n_components + 1)
            )
            coords = np.asarray(coords, dtype=int).reshape(-1, 2)
        else:
            coords = np.empty((0, 2), dtype=int)
        if len(coords) and exclude_border:
            h_img, w_img = mask.shape
            keep = (
                (coords[:, 0] > 0) & (coords[:, 0] < h_img - 1)
                & (coords[:, 1] > 0) & (coords[:, 1] < w_img - 1)
            )
            coords = coords[keep]
        if len(coords) and int(config.get("min_distance", 1)) > 1:
            coords = _greedy_fixed_nms(
                coords, dt[tuple(coords.T)], int(config["min_distance"])
            )
        return _coords_to_markers(coords, mask.shape)

    if method == "multiscale_log":
        sigmas = tuple(float(x) for x in config.get("sigmas", [2, 3, 4, 5, 6]))
        response = np.zeros(mask.shape, dtype=np.float32)
        x = np.asarray(features, dtype=np.float32)
        for sigma in sigmas:
            # Scale-normalized negative LoG responds positively at bright blobs.
            r = -sigma * sigma * ndi.gaussian_laplace(x, sigma=sigma)
            np.maximum(response, r, out=response)
        response[~mask] = 0
        coords = feature.peak_local_max(
            response,
            min_distance=int(config.get("min_distance", 6)),
            threshold_rel=float(config.get("threshold_rel", 0.1)),
            labels=mask,
            exclude_border=exclude_border,
        )
        return _coords_to_markers(coords, mask.shape)

    if method == "smoothed_h_maxima":
        sigma = float(config.get("smooth_sigma", 1.0))
        h = float(config.get("h", 0.75))
        smooth_dt = ndi.gaussian_filter(dt, sigma=sigma)
        maxima = morphology.h_maxima(smooth_dt, h=h) & mask
        components, n_components = ndi.label(maxima)
        if n_components:
            coords = ndi.maximum_position(
                smooth_dt, labels=components,
                index=np.arange(1, n_components + 1)
            )
            coords = np.asarray(coords, dtype=int).reshape(-1, 2)
        else:
            coords = np.empty((0, 2), dtype=int)
        if len(coords) and exclude_border:
            h_img, w_img = mask.shape
            keep = (
                (coords[:, 0] > 0) & (coords[:, 0] < h_img - 1)
                & (coords[:, 1] > 0) & (coords[:, 1] < w_img - 1)
            )
            coords = coords[keep]
        min_distance = int(config.get("min_distance", 4))
        if len(coords) and min_distance > 1:
            coords = _greedy_fixed_nms(
                coords, smooth_dt[tuple(coords.T)], min_distance
            )
        return _coords_to_markers(coords, mask.shape)

    if method == "smoothed_adaptive_nms":
        sigma = float(config.get("smooth_sigma", 1.0))
        smooth_dt = ndi.gaussian_filter(dt, sigma=sigma)
        coords = _plateau_peaks(smooth_dt, mask)
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        radii = smooth_dt[tuple(coords.T)]
        min_radius = float(config.get("min_radius", 2.5))
        keep = radii >= min_radius
        coords, radii = coords[keep], radii[keep]
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        if exclude_border:
            h_img, w_img = mask.shape
            keep = (
                (coords[:, 0] > 0) & (coords[:, 0] < h_img - 1)
                & (coords[:, 1] > 0) & (coords[:, 1] < w_img - 1)
            )
            coords, radii = coords[keep], radii[keep]
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        alpha = float(config.get("radius_factor", 0.8))
        order = np.argsort(radii)[::-1]
        accepted, accepted_radii = [], []
        cell_size = max(1, int(np.ceil(2.0 * alpha * float(radii.max()))))
        grid = {}
        for idx in order:
            point, radius = coords[idx], float(radii[idx])
            cell = (int(point[0] // cell_size), int(point[1] // cell_size))
            blocked = False
            for gy in range(cell[0] - 1, cell[0] + 2):
                for gx in range(cell[1] - 1, cell[1] + 2):
                    for accepted_idx in grid.get((gy, gx), ()):
                        delta = accepted[accepted_idx] - point
                        distance = float(np.hypot(delta[0], delta[1]))
                        required = alpha * (accepted_radii[accepted_idx] + radius)
                        if distance < required:
                            blocked = True
                            break
                    if blocked:
                        break
                if blocked:
                    break
            if not blocked:
                accepted_idx = len(accepted)
                accepted.append(point)
                accepted_radii.append(radius)
                grid.setdefault(cell, []).append(accepted_idx)
        return _coords_to_markers(np.asarray(accepted, dtype=int), mask.shape)

    if method == "adaptive_nms":
        coords = _plateau_peaks(dt, mask)
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        radii = dt[tuple(coords.T)]
        min_radius = float(config.get("min_radius", 2.5))
        keep = radii >= min_radius
        coords, radii = coords[keep], radii[keep]
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        if exclude_border and len(coords):
            h, w = mask.shape
            keep = (
                (coords[:, 0] > 0) & (coords[:, 0] < h - 1)
                & (coords[:, 1] > 0) & (coords[:, 1] < w - 1)
            )
            coords, radii = coords[keep], radii[keep]
        if len(coords) == 0:
            return _coords_to_markers(coords, mask.shape)
        alpha = float(config.get("radius_factor", 0.8))
        order = np.argsort(radii)[::-1]
        accepted, accepted_radii = [], []
        cell_size = max(1, int(np.ceil(2.0 * alpha * float(radii.max()))))
        grid = {}
        for idx in order:
            point, radius = coords[idx], float(radii[idx])
            cell = (int(point[0] // cell_size), int(point[1] // cell_size))
            blocked = False
            for gy in range(cell[0] - 1, cell[0] + 2):
                for gx in range(cell[1] - 1, cell[1] + 2):
                    for accepted_idx in grid.get((gy, gx), ()):
                        delta = accepted[accepted_idx] - point
                        distance = float(np.hypot(delta[0], delta[1]))
                        required = alpha * (accepted_radii[accepted_idx] + radius)
                        if distance < required:
                            blocked = True
                            break
                    if blocked:
                        break
                if blocked:
                    break
            if not blocked:
                accepted_idx = len(accepted)
                accepted.append(point)
                accepted_radii.append(radius)
                grid.setdefault(cell, []).append(accepted_idx)
        return _coords_to_markers(np.asarray(accepted, dtype=int), mask.shape)

    if method == "adaptive_global":
        components, _ = ndi.label(mask)
        radius = _adaptive_radius(dt, mask, components)
        factor = float(config.get("diameter_factor", 0.9))
        min_distance = int(np.clip(round(2.0 * radius * factor), 3, 24))
        coords = feature.peak_local_max(
            dt,
            min_distance=min_distance,
            labels=mask,
            exclude_border=exclude_border,
        )
        return _coords_to_markers(coords, mask.shape)

    raise ValueError(f"Unknown Part C seed-detection method: {method}")
