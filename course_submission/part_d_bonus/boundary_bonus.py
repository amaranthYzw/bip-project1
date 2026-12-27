"""仅用于 D 的传统图像处理候选。独立于标注、离线评分及 B4。输入为单像素种子。"""

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, segmentation, draw
from skimage.graph import route_through_array
import cv2

EXTRAS = ("Guard10", "Notch", "Path", "Hybrid")

METHODS = {}
for name in EXTRAS:
    METHODS[name] = {"method": name}


def lengths(base, cc, k):
    """每个前景连通域内 D0 最短的一对共享像素边数。"""
    # 一条边用「连通域编号、小标签、大标签」表示，横向和纵向一起计数。
    edges = []
    for labels, regions in [(base, cc), (base.T, cc.T)]:
        first = labels[:-1]
        second = labels[1:]
        shared = (first > 0) & (second > 0) & (first != second)
        low = np.minimum(first[shared], second[shared])
        high = np.maximum(first[shared], second[shared])
        edges.append(np.column_stack((regions[:-1][shared], low, high)))

    pairs, lengths = np.unique(np.vstack(edges), axis=0, return_counts=True)
    shortest = np.full(k.shape, np.inf)
    for pair, length in zip(pairs, lengths):
        region = pair[0]
        shortest[region] = min(shortest[region], length)
    return shortest


def endpoints(mask, pts):
    """找位于种子连线两侧且介于两个种子之间的凹点。使用凸包缺陷深度。"""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    con = max(contours, key=cv2.contourArea)
    if len(con) < 5:
        return
    hull = cv2.convexHull(con, returnPoints=False)
    try:
        defects = cv2.convexityDefects(con, hull)
    except cv2.error:
        return
    if defects is None:
        return
    vec = pts[1] - pts[0]
    scale = np.linalg.norm(vec)
    axis = vec / scale
    normal = np.array([-axis[1], axis[0]])
    eligible = []
    for start, end, idx, depth in defects[:, 0, :]:
        p = con[idx, 0, ::-1].copy()
        offset = p - pts[0]
        side = np.dot(offset, normal)
        fraction = np.dot(offset, axis) / scale
        if depth >= 256 * 1.5 and 0.1 <= fraction <= 0.9 and abs(side) >= 1:
            eligible.append((p, side, fraction, depth / 256.0))
    best = -np.inf
    ans = None
    for p, s, t, d in eligible:
        for q, u, v, e in eligible:
            if s <= 0 or u >= 0 or abs(t - v) > 0.45:
                continue
            score = (d + e) / (np.linalg.norm(p - q) + 1) / (1 + abs(t - v))
            if score > best:
                best, ans = score, (p, q)
    return ans


def local_split(mask, pts, ids, end, dt, gradient, kind):
    p, q = end
    if kind == "Path":
        # 低梯度和远离外缘的点代价较高，核中心附近额外惩罚。
        radius = max(1.0, float(dt[tuple(pts.T)].mean()))
        cost = 1.0 + 0.85 * np.minimum(dt / radius, 2.0) + 1.4 * (1.0 - gradient)
        cost[~mask] = np.inf
        cost[tuple(pts.T)] += 50.0
        try:
            path, _ = route_through_array(
                cost, tuple(p), tuple(q), fully_connected=True, geometric=True
            )
        except ValueError:
            return
        cut = tuple(np.asarray(path).T)
    else:
        cut = draw.line(p[0], p[1], q[0], q[1])
    if not mask[cut].all():
        return
    remain = mask.copy()
    remain[cut] = False
    cc, n = ndi.label(remain)
    hit = cc[tuple(pts.T)]
    if n != 2 or set(hit) != {1, 2}:
        return
    pix = np.bincount(cc.ravel())[1:]
    if min(pix) < 0.08 * mask.sum():
        return
    lookup = np.zeros(3, np.int32)
    lookup[hit] = ids
    # 仅回填切线像素。种子编号、实例个数、二值覆盖均保持不变。
    return segmentation.watershed(-dt, lookup[cc], mask=mask)


def propose(features, mask, markers, base, compact, dt, methods=EXTRAS):
    cc, n = ndi.label(mask)
    active = markers > 0
    k = np.bincount(cc[active], minlength=n + 1)

    flags = {}
    for key in ("short", "notches", "Notch", "Path"):
        flags[key] = np.zeros(n + 1, bool)
    outcome = {}
    if set(methods) & {"Guard10", "Hybrid"}:
        flags["short"] = lengths(base, cc, k) < 10
        use = (k >= 2) & ~flags["short"]
        guard = np.where(use[cc], compact, base)
        for m in ("Guard10", "Hybrid"):
            if m in methods:
                outcome[m] = guard.copy()
    for m in ("Notch", "Path"):
        if m in methods:
            outcome[m] = base.copy()
    if set(methods) & {"Notch", "Path", "Hybrid"}:
        smooth = filters.gaussian(features, 1.0, mode="nearest", preserve_range=True)
        g = np.hypot(filters.sobel_v(smooth), filters.sobel_h(smooth))

        if mask.any():
            level = np.percentile(g[mask], 95)
        else:
            level = 1.0
        g = np.clip(g / max(level, 1e-12), 0, 1)
        slices = ndi.find_objects(cc)
        for j in np.flatnonzero(k == 2):
            sl = slices[j - 1]
            area = cc[sl] == j
            pts = np.argwhere(active[sl] & area)
            ids = markers[sl][tuple(pts.T)]
            end = endpoints(area, pts)
            if end is None:
                continue
            flags["notches"][j] = True
            for kind in ("Notch", "Path"):
                if kind not in methods and not (kind == "Path" and "Hybrid" in methods):
                    continue
                lab = local_split(area, pts, ids, end, dt[sl], g[sl], kind)
                if lab is not None:
                    flags[kind][j] = True
                    if kind in outcome:
                        outcome[kind][sl][area] = lab[area]
                    if kind == "Path" and "Hybrid" in outcome:
                        outcome["Hybrid"][sl][area] = lab[area]
    return outcome, cc, flags


def separate_instances(features, mask, markers, config):
    method = config.get("method", "Guard10")
    if method not in EXTRAS:
        raise ValueError(method)
    dt = ndi.distance_transform_edt(mask)
    base = segmentation.watershed(-dt, markers, mask=mask)

    if method in ("Guard10", "Hybrid"):
        compact = segmentation.watershed(-dt, markers, mask=mask, compactness=0.5)
    else:
        compact = None
    candidates, _, _ = propose(features, mask, markers, base, compact, dt, [method])
    return candidates[method]
