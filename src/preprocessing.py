"""Part A. Convert one RGB field to a single nuclear feature map."""
import cv2
import numpy as np
from skimage import color


def preprocess(image, config):
    """Return a finite H × W float map. Larger values indicate stronger signal."""
    # RGB images may contain exact-black pixels. rgb2hed uses log(RGB),
    # so silence its expected log(0) floating-point warnings; keep the
    # resulting feature map unchanged and validate finiteness below.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        h = color.rgb2hed(image)[:, :, 0]
    if not np.isfinite(h).all():
        raise ValueError("Non-finite HED features")
    # Empty config returns the raw HED feature map.
    if not config:
        return h

    # 逐图限制高响应长尾，不使用外部参考图或人工标注。
    upper = np.percentile(h, config.get("percentile", 99.0))
    if upper > 0:
        h = np.minimum(h / upper, 1.0)

    # 中值滤波抑制孤立亮点，保留局部边缘。
    h = cv2.medianBlur(h.astype(np.float32), config.get("ksize", 5))

    # 仅扣除部分低频背景，保留弱染核的响应。
    bg = cv2.GaussianBlur(h, (0, 0), config.get("sigma", 18.0))
    return np.maximum(h - config.get("weight", 0.25) * bg, 0.0)
