"""辅助跟踪已在游戏画面中确认的巨型怪，不能只凭粉紫点判定怪物种类。"""

import cv2
import numpy as np

from minimap import _dots, _map_crop


def clear_nearby_field(image, scale):
    """旧危险记录失效后，只有能读到野外小地图且近处没有可疑粉点，才可复核解除。"""
    crop = _map_crop(image, scale)
    if crop is None:
        return None
    if len(_dots(crop, scale)) < 8:
        return False
    # 清除旧记录比识别新巨怪更保守。即使粉点粘连、重叠或太小，也不放行。
    b, g, r = cv2.split(crop[58:87, 58:87].astype(np.int16))
    return not np.any((b > 140) & (r > 160) & (b - g > 18) & (r - g > 25))


def giant_markers(image: np.ndarray, scale: float) -> list[tuple[float, float]]:
    """读取附近未锁定的粉紫标记。相对小地图圆心，向右、向下为正。"""
    crop = _map_crop(image, scale)
    if crop is None:
        return []
    # 仅看近处，排除地图边框、时间与远方图标。保留边缘余量以免截断大图标。
    b, g, r = cv2.split(crop[44:101, 44:101].astype(np.int16))
    pink = (b > 140) & (r > 160) & (b - g > 18) & (r - g > 25)
    bright = (r > 222) & (b > 218) & (g > 160) & (r - g > 38) & (b - g > 36) & (abs(r - b) < 20)
    if bright.sum() < 2:
        return []
    _, labels, stats, centers = cv2.connectedComponentsWithStats(pink.astype(np.uint8))
    points = []
    for i, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if not (9 <= area <= 21 and min(width, height) >= 3 and max(width, height) <= 6
                and abs(int(width) - int(height)) <= 2):
            continue
        region = np.s_[top:top + height, left:left + width]
        shape = labels[region] == i
        light = bright[region] & shape
        core = np.count_nonzero(light)
        if area > 18:
            # 较大的实拍圆点为五像素见方，四角留白，亮芯全部在内圈。
            # 拒绝粘连的箭头、方块和亮边图标，不能只放宽面积上限。
            if (width != 5 or height != 5 or shape[::4, ::4].any()
                    or not shape[1:4, 1:4].all() or not 2 <= core <= 6
                    or np.count_nonzero(light[1:4, 1:4]) != core):
                continue
        x, y = centers[i] - 28
        if 2 <= core <= area - 4 and x * x + y * y <= 24 ** 2:
            points.append((float(x), float(y)))
    # 仅在周边有足够多普通怪的野外使用，城镇中的粉紫图标容易混淆。
    if len(points) != 1:
        return []
    # 放大界面还原尺寸后再锐化容易丢失橙色边框，必要时用未锐化的同一帧复核。
    if len(_dots(crop, scale)) < 8 and (scale <= 1 or len(_dots(crop, 1)) < 8):
        return []
    return points
