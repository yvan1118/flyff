"""按粉红色锁定框与角色的相对位置判断是否已经近身。"""

from math import hypot, sqrt

import cv2
import numpy as np


def near_center(image: np.ndarray, scale: float) -> tuple[int, int] | None:
    """输入为游戏视口。只接受四个方向和位置都吻合的角标，遮挡不明时返回空值。"""
    if (image is None or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not 0.6 <= scale <= 3):
        return None
    height, width = image.shape[:2]
    cx, cy = width // 2, height // 2
    rx, ry = min(cx, round(285 * scale)), min(cy, round(285 * scale))
    if min(rx, ry) < 100 * scale:
        return None
    # 只检查角色周围，先把角标还原到基准界面尺寸。
    view = image[cy - ry:cy + ry, cx - rx:cx + rx]
    if scale != 1:
        view = cv2.resize(view, (round(2 * rx / scale), round(2 * ry / scale)))
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (167, 46, 208), (179, 149, 255))
    mask |= cv2.inRange(hsv, (0, 46, 208), (1, 149, 255))
    if cv2.countNonZero(mask) < 180:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    corners = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (13 <= w <= 26 and 10 <= h <= 26 and 95 <= area <= 340):
            continue
        # 四个箭头都沿对角线指向框心。用像素的相关系数排除圆斑、横条和文字。
        m = cv2.moments((labels[y:y + h, x:x + w] == i).astype(np.uint8))
        slope = m["mu11"] / sqrt(max(1, m["mu20"] * m["mu02"]))
        if abs(slope) >= .24:
            corners.append((float(x + w / 2), float(y + h / 2), slope))
    if len(corners) != 4:
        return None
    corners.sort(key=lambda p: p[1])
    tl, tr = sorted(corners[:2])
    bl, br = sorted(corners[2:])
    if not (tl[2] > 0 > tr[2] and br[2] > 0 > bl[2]):
        return None
    if max(abs(tl[1] - tr[1]), abs(bl[1] - br[1]), abs(tl[0] - bl[0]), abs(tr[0] - br[0])) > 7:
        return None
    span_x = (tr[0] + br[0] - tl[0] - bl[0]) / 2
    span_y = (bl[1] + br[1] - tl[1] - tr[1]) / 2
    # 拉远镜头时，实拍小蘑菇的四角中心间距只有约 59 × 64。
    # 小框仍须四角齐全，且近似正方形。离角色越远，越不能据此判断贴身。
    regular = 90 <= span_x <= 200 and 90 <= span_y <= 220 and .78 <= span_y / span_x <= 1.35
    compact = 55 <= span_x < 100 and 55 <= span_y < 104 and .90 <= span_y / span_x <= 1.19
    if not (regular or compact):
        return None
    # 角色身体位于视口中央。用实测框宽高归一化距离，俯视下前后方向会缩短。
    dx = sum(p[0] for p in corners) / 4 - view.shape[1] / 2
    dy = sum(p[1] for p in corners) / 4 - view.shape[0] / 2
    if hypot(dx / span_x, 1.35 * dy / span_y) > .92:
        return None
    return round(cx + dx * scale), round(cy + dy * scale)
