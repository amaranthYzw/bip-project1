"""B5+B7 与 D4 的受控组合。正式 D 接口只需本文件和 boundary_bonus.py。"""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

try:
    from part_d_bonus.boundary_bonus import propose
except ImportError:
    from boundary_bonus import propose

TAGS = ("K5", "Space", "K5_Space", "Path", "K5_Path", "SpacePath", "K5_SpacePath")

METHODS = {}
for key in TAGS:
    METHODS[key] = {"method": key}


def separate_instances(features, mask, markers, config):
    tag = config.get("method", "K5_Path")
    if tag not in TAGS:
        raise ValueError(tag)
    mask = np.asarray(mask, bool)
    cc, n = ndi.label(mask)
    dt = ndi.distance_transform_edt(mask)
    result = watershed(-dt, markers, mask=mask)

    # 先按连通区域收集种子。每个种子占一个像素。
    groups = {}
    for y, x in np.argwhere(markers > 0):
        region = cc[y, x]
        if region not in groups:
            groups[region] = []
        groups[region].append((y, x))

    # 默认采用普通分水岭。根据种子数量和间距选择紧致性参数。
    compactness = np.zeros(n + 1)
    for region, points in groups.items():
        if tag.startswith("K5") and len(points) >= 5:
            compactness[region] = 0.5
        if "Space" in tag and len(points) == 2:
            y1, x1 = points[0]
            y2, x2 = points[1]
            distance = np.hypot(y1 - y2, x1 - x2)
            spacing = distance / (dt[y1, x1] + dt[y2, x2])
            if spacing >= 1.5:
                compactness[region] = 0.5
            elif spacing >= 1.2:
                compactness[region] = 0.1

    # 通过检查的最小代价路径优先于紧致分水岭。
    if "Path" in tag:
        proposals, _, flags = propose(features, mask, markers, result, None, dt, ["Path"])
        accepted = flags["Path"]
        pixels = accepted[cc]
        result[pixels] = proposals["Path"][pixels]
        compactness[accepted] = 0

    for c in (0.1, 0.5):
        if np.any(compactness == c):
            labels = watershed(-dt, markers, mask=mask, compactness=c)
            pixels = compactness[cc] == c
            result[pixels] = labels[pixels]
    return result
