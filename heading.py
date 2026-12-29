"""从小地图双翼箭头估算镜头前方。坐标与地图相同，向右为正横轴，向下为正纵轴。"""

from functools import cache
from math import cos, sin

import cv2
import numpy as np


_ANGLES = np.deg2rad(np.arange(0, 360, 5))


def _map_center(image, scale):
    """同时验证小地图的黑色内圈和金色外圈，允许右边留有零到八像素边框。"""
    height, width = image.shape[:2]
    if height < 201 * scale or width < 180 * scale + 8:
        return None
    cx, cy = width - 90 * scale, 113 * scale
    radii = np.array([74, 75, 76, 77, 84, 85, 86, 87])[:, None] * scale
    x = np.rint(cx + radii * np.cos(_ANGLES)).astype(int) - np.arange(9)[:, None, None]
    y = np.rint(cy + radii * np.sin(_ANGLES)).astype(int)
    rings = image[y, x].astype(np.float32)
    dark = (rings[:, :4].mean(axis=-1) < 72).mean(axis=1)
    b, g, r = rings[:, 4:].transpose(3, 0, 1, 2)
    gold = ((r > 138) & (g > 99) & (r - b > 30)).mean(axis=1)
    score = (dark * gold).mean(axis=1)
    best = int(np.argmax(score))
    if score[best] < 0.16 or np.mean(dark[best] * gold[best] > 0) < 0.6:
        return None
    return round(cx - best), round(cy)


@cache
def _probes():
    """按五度间隔预计算两翼和白翼外侧的采样点，避免逐帧旋转图像。"""
    # 以两翼凹口为原点。箭尖在前方约 15 像素，翼尾在后方约 10 像素、两侧各 7.5 像素。
    side, ahead = np.mgrid[-11:12, -13:19]
    wing = (side > 0) & (side < 0.3 * (15 - ahead)) & (side > -0.79 * ahead)
    mask = wing.astype(np.uint8)
    outer = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > cv2.dilate(mask, np.ones((3, 3), np.uint8))
    c, s = np.cos(_ANGLES)[:, None], np.sin(_ANGLES)[:, None]

    def rotate(forward, right):
        # 以白翼的形心定位。箭尖与小地图圆心之间的偏移会随转向改变。
        forward, right = forward - 2, right + 2.5
        x = np.rint(c * forward - s * right).astype(int)
        y = np.rint(s * forward + c * right).astype(int)
        return y, x

    return (rotate(ahead[wing], -side[wing]), rotate(ahead[wing], side[wing]),
            rotate(ahead[outer], -side[outer]))


def _arrow(patch):
    b, g, r = cv2.split(patch.astype(np.float32))
    white = np.clip((np.minimum(np.minimum(b, g), r) - 172) / 67, 0, 1)
    # 灰翼略带紫色，亮度低于白翼。降低地图黄色底色和浅色河流的影响。
    grey = np.clip(1 - abs((r + g) * 0.5 - 146) / 66, 0, 1) * np.clip((b - r + 85) / 63, 0, 1)
    count, labels, stats, centers = cv2.connectedComponentsWithStats((white > 0.45).astype(np.uint8))
    candidates = []
    light_wing, dark_wing, outside = _probes()
    for i in range(1, count):
        x, y = np.rint(centers[i]).astype(int)
        if not (16 <= stats[i, cv2.CC_STAT_AREA] <= 110 and abs(x - 30) <= 12 and abs(y - 30) <= 12):
            continue
        _, edges, _ = cv2.minAreaRect(cv2.findNonZero((labels == i).astype(np.uint8)))
        if max(edges) < max(9, 1.6 * min(edges)):
            continue

        def sample(channel, offsets):
            return channel[y + offsets[0], x + offsets[1]].mean(axis=1)

        light = sample(white, light_wing)
        dark = sample(grey, dark_wing)
        scores = light + 0.65 * dark - 0.53 * sample(white, outside)
        best = int(np.argmax(scores))
        # 若相差至少三十度的另一个方向也很像箭头，不据此回走。
        rival = np.roll(scores, -best)[6:-5].max()
        if (light[best] >= 0.45 and dark[best] >= 0.10
                and scores[best] >= 0.60 and scores[best] - rival >= 0.07):
            candidates.append(best)
    if len(candidates) != 1:
        return None
    angle = _ANGLES[candidates[0]]
    return cos(angle), sin(angle)


def heading(image: np.ndarray, scale: float) -> tuple[float, float] | None:
    """输入从角色面板原点裁剪的 BGR 画面和界面缩放，返回前方单位向量或空值。"""
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not 0.5 <= scale <= 3.0:
        return None
    center = _map_center(image, scale)
    if center is None:
        return None
    x, y = center
    transform = np.array([[scale, 0, x - 30 * scale], [0, scale, y - 30 * scale]], np.float32)
    patch = cv2.warpAffine(image, transform, (61, 61), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return _arrow(patch)
